! c = alpha op(a) op(b) + beta c: the matrix product in which the program spends most of its time, with the interface of BLAS.
! With this file it needs no library. What stays where decides the speed:
!
! - The innermost loop keeps a tile of c, HIGH x WIDE numbers, in the registers of a core. That is `tile`, five lines long.
! - Around it a core keeps some columns of b and of c in its own cache until they have seen all rows of a block of a.
! - That block, TALL x DEEP numbers, waits in the cache that all cores share. So c travels to main memory and back only once for
!   every DEEP columns of a.
!
! Both factors are copied into narrow strips first, which the innermost loop reads in order. b stays where it is if c has few rows:
! then the copy would take longer than what it saves. The Makefile sets WIDE_VECTORS for processors with AVX-512.
module tiles
  use, intrinsic :: iso_fortran_env, only: sp => real32, i8 => int64
  implicit none
#ifdef WIDE_VECTORS
  integer, parameter :: VECTOR = 16, WIDE = 14                          ! 28 of the 32 registers hold the tile
#else
  integer, parameter :: VECTOR = 8, WIDE = 6                            ! 12 of 16
#endif
  integer, parameter :: HIGH = 2 * VECTOR, MOST = 84                    ! columns that a core takes at a time: a multiple of both WIDEs
  integer, parameter :: SLICE = 256, DEEP = 4 * SLICE, TALL = 1536      ! a block of a consists of slices
  integer, parameter :: FEW = 192
contains
  ! c = c + alpha a b for one tile, whose first m rows and n columns are wanted
  pure subroutine tile(k, a, b, alpha, c, ldc, m, n)
    integer, intent(in) :: k, ldc, m, n
    real(sp), intent(in) :: alpha, a(HIGH, k), b(WIDE, k)
    real(sp), intent(inout) :: c(ldc, *)
    real(sp) :: t(HIGH, WIDE)
    integer :: i, j, p
    t = 0
    do p = 1, k
      !GCC$ unroll 14
      do j = 1, WIDE
        !$omp simd simdlen(VECTOR)
        do i = 1, HIGH; t(i, j) = t(i, j) + a(i, p) * b(j, p); end do
      end do
    end do
    call add(t, alpha, c, ldc, m, n)
  end subroutine
  ! the same where b was not copied: row p of b is spread over its columns
  pure subroutine tile_in_place(k, a, b, ldb, alpha, c, ldc, m)
    integer, intent(in) :: k, ldb, ldc, m
    real(sp), intent(in) :: alpha, a(HIGH, k), b(ldb, *)
    real(sp), intent(inout) :: c(ldc, *)
    real(sp) :: t(HIGH, WIDE)
    integer :: i, j, p
    t = 0
    do p = 1, k
      !GCC$ unroll 14
      do j = 1, WIDE
        !$omp simd simdlen(VECTOR)
        do i = 1, HIGH; t(i, j) = t(i, j) + a(i, p) * b(p, j); end do
      end do
    end do
    call add(t, alpha, c, ldc, m, WIDE)
  end subroutine
  pure subroutine add(t, alpha, c, ldc, m, n)
    integer, intent(in) :: ldc, m, n
    real(sp), intent(in) :: t(HIGH, WIDE), alpha
    real(sp), intent(inout) :: c(ldc, *)
    integer :: j
    if (m == HIGH .and. n == WIDE) then                                 ! sizes that the compiler knows are faster
      do j = 1, WIDE; c(1:HIGH, j) = c(1:HIGH, j) + alpha * t(:, j); end do
    else
      do j = 1, n; c(1:m, j) = c(1:m, j) + alpha * t(1:m, j); end do
    end if
  end subroutine

  ! m <= HIGH rows of op(a) as a strip, filled up with zeros
  pure subroutine strip_of_a(q, a, lda, turned, m, k)
    integer, intent(in) :: lda, m, k
    logical, intent(in) :: turned
    real(sp), intent(in) :: a(lda, *)
    real(sp), intent(out) :: q(HIGH, k)
    integer :: i, p, at
    if (.not. turned) then
      do p = 1, k; q(1:m, p) = a(1:m, p); q(m + 1:, p) = 0; end do
    else
      do at = 0, k - 1, 16                                              ! in small squares, so that both sides stay in the cache
        do i = 1, m
          do p = at + 1, min(at + 16, k); q(i, p) = a(p, i); end do
        end do
      end do
      if (m < HIGH) q(m + 1:, :) = 0
    end if
  end subroutine
  ! n columns of op(b) as strips of WIDE columns
  pure subroutine strips_of_b(q, b, ldb, turned, n, k)
    integer, intent(in) :: ldb, n, k
    logical, intent(in) :: turned
    real(sp), intent(in) :: b(ldb, *)
    real(sp), intent(out) :: q(WIDE, k, (n + WIDE - 1) / WIDE)
    integer :: s, j, p, at, here
    do s = 1, (n + WIDE - 1) / WIDE
      at = (s - 1) * WIDE; here = min(WIDE, n - at)
      if (turned) then
        do p = 1, k; q(1:here, p, s) = b(at + 1:at + here, p); q(here + 1:, p, s) = 0; end do
      else
        do j = 1, here
          do p = 1, k; q(j, p, s) = b(p, at + j); end do
        end do
        q(here + 1:, :, s) = 0
      end if
    end do
  end subroutine
end module

subroutine sgemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
  use tiles
  use omp_lib, only: omp_get_max_threads, omp_in_parallel
  implicit none
  character, intent(in) :: ta, tb
  integer, intent(in) :: m, n, k, lda, ldb, ldc
  real(sp), intent(in) :: alpha, beta, a(lda, *), b(ldb, *)
  real(sp), intent(inout) :: c(ldc, *)
  real(sp), allocatable :: block(:), common(:)                          ! the block of a, and strips of b that all threads read
  real(sp), allocatable, save :: own(:)                                 ! strips of b that one thread needs
  !$omp threadprivate(own)
  integer :: i, j, i0, i1, j0, k0, s, at, ia, ib, mb, kb, rows, columns, depth, whole, threads, across, down
  logical :: turned_a, turned_b, stays, together
  if (m < 1 .or. n < 1) return
  if (alpha == 0 .or. k < 1) then
    do j = 1, n; if (beta == 0) then; c(1:m, j) = 0; else; c(1:m, j) = beta * c(1:m, j); end if; end do
    return
  end if
  turned_a = index('Nn', ta) == 0; turned_b = index('Nn', tb) == 0
  threads = merge(1, omp_get_max_threads(), omp_in_parallel() .or. real(m) * n * k < 200000)

  ! The pieces of the work: some columns of c and all rows, or, if there are few columns, some rows as well. Then all threads read the same strips of b
  stays = .not. turned_b .and. m <= FEW
  across = n / (4 * threads) / WIDE * WIDE; down = min(m, TALL)
  if (threads > 1 .and. n < 4 * threads * WIDE) then
    across = n; down = (down / (4 * threads) + HIGH) / HIGH * HIGH
  end if
  across = min(max(across, WIDE), MOST); together = across == n .and. down < min(m, TALL) .and. .not. stays
  allocate (block(up(min(m, TALL), HIGH) * min(k, DEEP)), common(merge(up(min(n, MOST), WIDE) * min(k, DEEP), 1, together)))

  !$omp parallel num_threads(threads) default(shared) &
  !$omp private(i, j, i0, i1, j0, k0, s, at, ia, ib, mb, kb, rows, columns, depth, whole)
  if (.not. allocated(own)) allocate (own(MOST * SLICE))
  do i0 = 0, m - 1, TALL
    do k0 = 0, k - 1, DEEP
      mb = min(m - i0, TALL); kb = min(k - k0, DEEP)
      if (together) then
        !$omp do schedule(static)
        do s = 0, kb - 1, SLICE
          depth = min(kb - s, SLICE); at = k0 + s
          call strips_of_b(common(s * up(n, WIDE) + 1), b(first(at, 0, turned_b), first(0, at, turned_b)), ldb, turned_b, n, depth)
        end do
        !$omp end do nowait
      end if
      !$omp do schedule(static)
      do i = 0, mb - 1, HIGH
        do s = 0, kb - 1, SLICE
          depth = min(kb - s, SLICE); at = k0 + s
          call strip_of_a(block(s * up(mb, HIGH) + i * depth + 1), a(first(i0 + i, at, turned_a), first(at, i0 + i, turned_a)), lda, &
                          turned_a, min(HIGH, mb - i), depth)
        end do
      end do
      !$omp do collapse(2) schedule(dynamic)
      do j0 = 0, n - 1, across
        do i1 = 0, mb - 1, down
          columns = min(n - j0, across); rows = min(mb - i1, down)
          if (k0 == 0 .and. beta /= 1) then
            do j = j0 + 1, j0 + columns
              associate (part => c(i0 + i1 + 1:i0 + i1 + rows, j))
                if (beta == 0) then; part = 0; else; part = beta * part; end if
              end associate
            end do
          end if
          do s = 0, kb - 1, SLICE
            depth = min(kb - s, SLICE); at = k0 + s
            whole = merge(columns / WIDE * WIDE, 0, stays)              ! so many columns need no copy
            if (whole < columns .and. .not. together) call strips_of_b(own, b(first(at, j0 + whole, turned_b), first(j0 + whole, at, turned_b)), &
                                                                       ldb, turned_b, columns - whole, depth)
            do i = i1, i1 + rows - 1, HIGH
              ia = s * up(mb, HIGH) + i * depth + 1
              do j = 0, whole - 1, WIDE
                call tile_in_place(depth, block(ia), b(at + 1, j0 + j + 1), ldb, alpha, c(i0 + i + 1, j0 + j + 1), ldc, min(HIGH, mb - i))
              end do
              do j = whole, columns - 1, WIDE
                ib = (j - whole) * depth + 1
                if (together) then
                  call tile(depth, block(ia), common(s * up(n, WIDE) + ib), alpha, c(i0 + i + 1, j + 1), ldc, min(HIGH, mb - i), min(WIDE, n - j))
                else
                  call tile(depth, block(ia), own(ib), alpha, c(i0 + i + 1, j0 + j + 1), ldc, min(HIGH, mb - i), min(WIDE, columns - j))
                end if
              end do
            end do
          end do
        end do
      end do
    end do
  end do
  !$omp end parallel
contains
  pure integer function up(x, unit)                                     ! to the next multiple
    integer, intent(in) :: x, unit
    up = (x + unit - 1) / unit * unit
  end function
  pure integer function first(row, column, turned)                      ! where op(x) begins in x: called once for each of its sides
    integer, intent(in) :: row, column
    logical, intent(in) :: turned
    first = merge(column, row, turned) + 1
  end function
end subroutine
