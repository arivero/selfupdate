! One transformer block, there and back, on an NVIDIA card: Fortran for any compiler, which calls the CUDA functions of the C
! program (../c/ops_cuda.cu and ../c/quick_cuda.cu) through iso_c_binding. The same as block.f90 and block_card.cuf, with the
! same routines for the rest of the program. A column here is a row in C, so the numbers lie in the same order and nothing has
! to be turned. States climb through the block as block.f90 writes it down; the training step is made for speed. How: ../c/quick.h.
module blocks
  use, intrinsic :: iso_c_binding
  use basics
  use files
  implicit none
  private
  public :: block, load, there, prepare, learn, adapters, improve, give, fast          ! what the rest of the program needs

  type matrix
    integer(c_long) :: in = 0, out = 0, rank = 0                        ! rank 0: it has no adapter
    type(c_ptr) :: W = c_null_ptr, low = c_null_ptr                     ! (in, out); and A x
    type(c_ptr) :: A, B, dA, dB                                         ! (rank, in) and (out, rank), and their gradients
  end type
  type lesson                                                           ! states that enter the block, and those that shall leave it
    type(c_ptr) :: x = c_null_ptr, goal = c_null_ptr, known = c_null_ptr  ! known: norm(x), and the products of Q, K and V with it
    integer(c_size_t) :: room = 0
  end type
  ! ---- for the training step. Arrays with a * hold bfloat16 if the products are brief, else 32-bit numbers
  type group                                                            ! matrices with the same input, as one: y = W x + B t, t = scale A x
    integer(c_long) :: in = 0, out = 0, r = 0, ld = 0                   ! r: the ranks of its adapters together
    integer(c_long), allocatable :: each(:)                             ! the outputs of each matrix. All have the same rank
    type(c_ptr) :: A, B, dA, dB                                         ! * (in, r) and * (out, r), and the gradients: (r, in), (out, r)
    type(c_ptr) :: W                                                    ! * (ld, out + r): [W A; B 0], columns that give y from [x; t], and back
  end type
  type, bind(C) :: seat                                                 ! one token of the batch: its states, and where it sits in the attention
    type(c_ptr) :: x, y, known
    integer(c_int) :: base, high, place, text
  end type
  type, bind(C) :: piece                                                ! A or B of one adapter: see ../c/quick.h
    integer(c_size_t) :: first, many
    type(c_ptr) :: grad, to, big
    integer(c_long) :: cols, gu, gv, tu, tv, ld, second
  end type
  integer, parameter :: AT_ONCE = 64
  type, bind(C) :: span                                                 ! where a text is: its length, its first row in Z, its place among the cells, and that of its weights
    integer(c_int) :: rows, first, base, high
    integer(c_size_t) :: weights
  end type
  type, bind(C) :: triangles                                            ! what the attention on the tensor cores needs: see ../c/attend_cuda.cu
    type(c_ptr) :: Q, K, V, Z, dQ, P, E
    integer(c_long) :: ldz, heads, groups
    real(c_float) :: scale
    type(span) :: text(AT_ONCE)
  end type
  type pack                                                             ! texts of similar length, side by side in the attention
    integer(c_long) :: first, texts, high
    integer(c_size_t) :: base, offset
  end type
  type quick
    type(group) :: g(4)
    type(piece) :: part(14)
    logical :: halves = .false., grow = .false.                         ! products in 32 bits as two brief ones: see large(); the room has to be made anew
    integer(c_long) :: rows = 0, ldk, lda, ldz, ldo, ldb, ldg, ldm      ! how far the columns are apart: behind the states is room for t
    integer(c_size_t) :: cells = 0, squares = 0
    type(c_ptr) :: all(24) = c_null_ptr                                 ! what is made anew for every block
    integer :: arrays = 0
    type(c_ptr), dimension(1) :: a, more, s3, z, o, b, gu, mm, mid, lack, s, hi, lo, seats, len, c, qp, kp, vp, zp, p, dp, dS
  end type
  type block
    type(matrix) :: m(7)
    type(lesson) :: from(2)                                             ! the taught texts, and the ordinary ones
    type(quick) :: q
    real(sp) :: scale = 2
    type(c_ptr) :: norm1 = c_null_ptr, norm2 = c_null_ptr, normq = c_null_ptr, normk = c_null_ptr
    type(c_ptr) :: x, y, a, qx, kx, qn, kn, vx, z, mid, b, g, u, mm, one, sq, sk, sb, pos, p = c_null_ptr
    type(c_ptr) :: par = c_null_ptr, grad, mean, square                 ! all adapters in one piece, gradients, Adam's averages
    integer(c_size_t) :: pars = 0, squares = 0                          ! how many numbers; and the room for attention weights
    integer(c_long) :: rows = 0, texts = 0                              ! the room for tokens; the texts of the batch
    integer(c_long), allocatable :: start(:), len(:)
  end type
  integer, parameter :: LONGEST = 4096
  integer(c_long), parameter :: RANKS = 256                             ! room for adapters of up to this rank
  type(c_ptr), save :: cs = c_null_ptr                                  ! rotary positions
  integer, save :: way = 0                                              ! of the products: 0 in 32 bits, 1 TF32, 2 brief
  integer(c_long), save :: H, HD, GD, M, Hs, Gs, D1                     ! wide, heads d, groups d, units, heads, groups, d
  integer, parameter :: QKV = 1, OUTPUT = 2, MLP = 3, LAST = 4          ! the groups
  real(sp), parameter :: SIMILAR = 0.75                                 ! the shortest text of a pack has this share of the longest at least

  interface                                                             ! see ../c/ops.h, and quick.h further down
    function card(n) bind(C) result(p)
      import :: c_ptr, c_size_t
      integer(c_size_t), value :: n
      type(c_ptr) :: p
    end function
    subroutine drop(x) bind(C)
      import :: c_ptr
      type(c_ptr), value :: x
    end subroutine
    subroutine move(to, from, n) bind(C)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: to, from
      integer(c_size_t), value :: n
    end subroutine
    subroutine zero(x, n) bind(C)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: x
      integer(c_size_t), value :: n
    end subroutine
    subroutine finish() bind(C)
    end subroutine
    subroutine tf32(on) bind(C, name='fast')
      import :: c_int
      integer(c_int), value :: on
    end subroutine
    subroutine gemm(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc) bind(C)
      import :: c_ptr, c_int, c_long, c_float
      integer(c_int), value :: ta, tb
      integer(c_long), value :: m, n, k, lda, ldb, ldc
      real(c_float), value :: alpha, beta
      type(c_ptr), value :: A, B, C
    end subroutine
    subroutine add(y, x, n) bind(C)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: y, x
      integer(c_size_t), value :: n
    end subroutine
    subroutine silu(m, g, u, n) bind(C)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: m, g, u
      integer(c_size_t), value :: n
    end subroutine
    subroutine rms_norm(y, s, x, w, rows, d, eps) bind(C)
      import :: c_ptr, c_long, c_float
      type(c_ptr), value :: y, s, x, w
      integer(c_long), value :: rows, d
      real(c_float), value :: eps
    end subroutine
    subroutine turn(x, rows, heads, d, pos, cs, back) bind(C)
      import :: c_ptr, c_long, c_int
      type(c_ptr), value :: x, pos, cs
      integer(c_long), value :: rows, heads, d
      integer(c_int), value :: back
    end subroutine
    function attention_room(heads, squares) bind(C) result(n)
      import :: c_long, c_double, c_size_t
      integer(c_long), value :: heads
      real(c_double), value :: squares
      integer(c_size_t) :: n
    end function
    subroutine attention(z, p, q, k, v, texts, start, len, heads, groups, d, scale) bind(C)
      import :: c_ptr, c_long, c_float
      type(c_ptr), value :: z, p, q, k, v
      integer(c_long), value :: texts, heads, groups, d
      integer(c_long), intent(in) :: start(*), len(*)
      real(c_float), value :: scale
    end subroutine
    integer(c_int) function is_brief(x, n) bind(C)
      import :: c_ptr, c_int, c_size_t
      type(c_ptr), value :: x
      integer(c_size_t), value :: n
    end function
    subroutine q_send(to, from, bytes) bind(C)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: to, from
      integer(c_size_t), value :: bytes
    end subroutine
    subroutine q_shorten(to, ldt, from, rows, cols, brief) bind(C)
      import :: c_ptr, c_long, c_int
      type(c_ptr), value :: to, from
      integer(c_long), value :: ldt, rows, cols
      integer(c_int), value :: brief
    end subroutine
    subroutine q_product(way, ta, tb, m, n, k, alpha, A, lda, sa, B, ldb, sb, beta, C, ldc, sc, full, many) bind(C)
      import :: c_ptr, c_int, c_long, c_float
      integer(c_int), value :: way, ta, tb, full
      integer(c_long), value :: m, n, k, lda, sa, ldb, sb, ldc, sc, many
      real(c_float), value :: alpha, beta
      type(c_ptr), value :: A, B, C
    end subroutine
    subroutine q_halves(hi, lo, ldt, x, ldx, rows, in, more) bind(C)
      import :: c_ptr, c_long
      type(c_ptr), value :: hi, lo, x
      integer(c_long), value :: ldt, ldx, rows, in, more
    end subroutine
    subroutine q_gather(a, ld, seats, rows, H, brief) bind(C)
      import :: c_ptr, c_long, c_int
      type(c_ptr), value :: a, seats
      integer(c_long), value :: ld, rows, H
      integer(c_int), value :: brief
    end subroutine
    subroutine q_enter(to, seats, rows, skip, more, ldm, w, cs, many, d, eps, brief) bind(C)
      import :: c_ptr, c_long, c_int, c_float
      type(c_ptr), value :: to, seats, more, w, cs
      integer(c_long), value :: rows, skip, ldm, many, d
      real(c_float), value :: eps
      integer(c_int), value :: brief
    end subroutine
    subroutine q_enter_back(dq, ld, from, seats, rows, skip, more, ldm, w, cs, many, d, eps, brief) bind(C)
      import :: c_ptr, c_long, c_int, c_float
      type(c_ptr), value :: dq, from, seats, more, w, cs
      integer(c_long), value :: ld, rows, skip, ldm, many, d
      real(c_float), value :: eps
      integer(c_int), value :: brief
    end subroutine
    subroutine q_choose(p, S, len, texts, T, heads, brief) bind(C)
      import :: c_ptr, c_long, c_int
      type(c_ptr), value :: p, S, len
      integer(c_long), value :: texts, T, heads
      integer(c_int), value :: brief
    end subroutine
    subroutine q_choose_back(dp, dS, p, len, texts, T, heads, brief) bind(C)
      import :: c_ptr, c_long, c_int
      type(c_ptr), value :: dp, dS, p, len
      integer(c_long), value :: texts, T, heads
      integer(c_int), value :: brief
    end subroutine
    integer(c_int) function q_triangles(a, texts, longest, d, back) bind(C)
      import :: triangles, c_long, c_int
      type(triangles), intent(in) :: a
      integer(c_long), value :: texts, longest, d
      integer(c_int), value :: back
    end function
    subroutine q_carry(rows_, ld, cells, seats, rows, heads, d, back, brief) bind(C)
      import :: c_ptr, c_long, c_int
      type(c_ptr), value :: rows_, cells, seats
      integer(c_long), value :: ld, rows, heads, d
      integer(c_int), value :: back, brief
    end subroutine
    subroutine q_middle(mid, b, ldb, lack, s, o, ldo, seats, w, rows, H, branch, eps, brief) bind(C)
      import :: c_ptr, c_long, c_int, c_float
      type(c_ptr), value :: mid, b, lack, s, o, seats, w
      integer(c_long), value :: ldb, ldo, rows, H
      real(c_float), value :: branch, eps
      integer(c_int), value :: brief
    end subroutine
    subroutine q_silu(m, ldm, gu, ld, rows, units, brief) bind(C)
      import :: c_ptr, c_long, c_int
      type(c_ptr), value :: m, gu
      integer(c_long), value :: ldm, ld, rows, units
      integer(c_int), value :: brief
    end subroutine
    subroutine q_miss(dy, ld, lack, c, rows, H, branch, brief) bind(C)
      import :: c_ptr, c_long, c_int, c_float
      type(c_ptr), value :: dy, lack, c
      integer(c_long), value :: ld, rows, H
      real(c_float), value :: branch
      integer(c_int), value :: brief
    end subroutine
    subroutine q_silu_back(gu, ld, dm, ldm, rows, units, brief) bind(C)
      import :: c_ptr, c_long, c_int
      type(c_ptr), value :: gu, dm
      integer(c_long), value :: ld, ldm, rows, units
      integer(c_int), value :: brief
    end subroutine
    subroutine q_middle_back(dmid, ld, db, ldb, mid, lack, s, c, w, rows, H, branch, brief) bind(C)
      import :: c_ptr, c_long, c_int, c_float
      type(c_ptr), value :: dmid, db, mid, lack, s, c, w
      integer(c_long), value :: ld, ldb, rows, H
      real(c_float), value :: branch
      integer(c_int), value :: brief
    end subroutine
    subroutine q_learn(par, m, v, grad, part, n, rate, step, brief) bind(C)
      import :: c_ptr, c_size_t, c_int, c_float, piece
      type(c_ptr), value :: par, m, v, grad
      type(piece), intent(in) :: part(14)
      integer(c_size_t), value :: n
      real(c_float), value :: rate
      integer(c_int), value :: step, brief
    end subroutine
  end interface

contains
  type(c_ptr) function at(p, n)                                         ! the address n numbers further on
    type(c_ptr), intent(in) :: p
    integer(c_size_t), intent(in) :: n
    at = transfer(transfer(p, 0_c_intptr_t) + 4 * n, c_null_ptr)
  end function

  subroutine load(b, L)
    type(block), intent(inout) :: b
    integer, intent(in) :: L                                            ! counted from 0, as in the file
    character(64) :: pre
    integer :: i, in(7), out(7)
    if (.not. c_associated(cs)) call positions()
    in = [wide, wide, wide, heads * d, wide, wide, units]
    out = [heads * d, groups * d, groups * d, wide, units, units, wide]
    write (pre, '("model.layers.",i0,".")') L
    do i = 1, 7
      b%m(i)%in = in(i); b%m(i)%out = out(i); call put(trim(place(i))//'.weight', b%m(i)%W)
    end do
    call put('input_layernorm.weight', b%norm1); call put('post_attention_layernorm.weight', b%norm2)
    call put('self_attn.q_norm.weight', b%normq); call put('self_attn.k_norm.weight', b%normk)
  contains
    subroutine put(name, p)                                             ! from the file to the card; p stays null if there is none
      character(*), intent(in) :: name
      type(c_ptr), intent(inout) :: p
      real(sp), allocatable, target :: x(:)
      call tensor(trim(pre)//name, x)
      if (.not. allocated(x)) return
      if (.not. c_associated(p)) p = card(size(x, kind=c_size_t))
      call move(p, c_loc(x), size(x, kind=c_size_t)); call finish()
    end subroutine
  end subroutine
  subroutine positions()
    real(sp), allocatable, target :: t(:, :)
    real(dp) :: angle
    integer :: r, j
    H = wide; HD = heads * d; GD = groups * d; M = units; Hs = heads; Gs = groups; D1 = d
    allocate (t(d, 0:LONGEST - 1))
    do r = 0, LONGEST - 1
      do j = 1, d / 2
        angle = r / theta**(real(j - 1, dp) / (d / 2)); t(j, r) = real(cos(angle), sp); t(d / 2 + j, r) = real(sin(angle), sp)
      end do
    end do
    cs = card(size(t, kind=c_size_t)); call move(cs, c_loc(t), size(t, kind=c_size_t)); call finish()
  end subroutine

  ! room on the card for n tokens and their attention weights
  subroutine make_room(b, n, squares)
    type(block), intent(inout) :: b
    integer(c_long), intent(in) :: n
    integer(c_size_t), intent(in) :: squares
    integer(c_long) :: r
    integer :: i
    logical :: had
    r = n + n / 8
    if (n > b%rows) then
      had = b%rows > 0; b%rows = r
      call new(b%x, H); call new(b%y, H); call new(b%a, H); call new(b%mid, H); call new(b%b, H); call new(b%qx, HD); call new(b%qn, HD)
      call new(b%z, HD); call new(b%kx, GD); call new(b%kn, GD); call new(b%vx, GD); call new(b%g, M); call new(b%u, M); call new(b%mm, M)
      call new(b%one, 1_c_long); call new(b%sq, Hs); call new(b%sk, Gs); call new(b%sb, 1_c_long); call new(b%pos, 1_c_long)
      do i = 1, 7; call new(b%m(i)%low, RANKS); end do
    end if
    if (squares > b%squares) then
      if (b%squares > 0) call drop(b%p)
      b%squares = squares; b%p = card(squares)
    end if
  contains
    subroutine new(p, width)
      type(c_ptr), intent(inout) :: p
      integer(c_long), intent(in) :: width
      if (had) call drop(p)
      p = card(int(r * width, c_size_t))
    end subroutine
  end subroutine

  ! y = (W' + s B A) x
  subroutine linear(b, i, x, n, y)
    type(block), intent(in) :: b
    integer, intent(in) :: i
    type(c_ptr), intent(in) :: x, y
    integer(c_long), intent(in) :: n
    associate (w => b%m(i))
      call gemm(0, 1, n, w%out, w%in, 1.0, x, w%in, w%W, w%in, 0.0, y, w%out)
      if (w%rank == 0) return
      call gemm(0, 0, n, w%rank, w%in, 1.0, x, w%in, w%A, w%rank, 0.0, w%low, w%rank)
      call gemm(0, 0, n, w%out, w%rank, b%scale, w%low, w%rank, w%B, w%out, 1.0, y, w%out)
    end associate
  end subroutine

  subroutine there(b, x, start, len, y)
    type(block), intent(inout) :: b
    real(sp), intent(in), contiguous, target :: x(:, :)
    integer, intent(in) :: start(:), len(:)
    real(sp), allocatable, intent(inout), target :: y(:, :)
    if (allocated(y)) then; if (size(y, 2) /= size(x, 2) .or. size(y, 1) /= wide) deallocate (y); end if
    if (.not. allocated(y)) allocate (y(wide, size(x, 2)))
    call place_texts(b, start, len)
    call move(b%x, c_loc(x), size(x, kind=c_size_t))
    call forward(b, size(x, 2, c_long))
    call move(c_loc(y), b%y, size(y, kind=c_size_t)); call finish()
  end subroutine
  ! ---- the training step. What is different here from forward() and its mirror image is told in ../c/quick.h
  integer(c_size_t) function places(n)                                  ! so many places of a 32-bit array do n numbers of an array with a * take
    integer(c_long), intent(in) :: n
    places = merge((n + 1) / 2, n, way == 2)
  end function
  type(c_ptr) function spot(p, n, short)                                ! number n of such an array, counted from 0
    type(c_ptr), intent(in) :: p
    integer(c_long), intent(in) :: n
    logical, intent(in), optional :: short                              ! the array holds bfloat16 in any case
    logical :: s
    s = way == 2
    if (present(short)) s = s .or. short
    spot = transfer(transfer(p, 0_c_intptr_t) + merge(2, 4, s) * n, c_null_ptr)
  end function
  subroutine prepare(b, x, goal, px, pgoal)                             ! what the steps are taken from goes to the card
    type(block), intent(inout), target :: b
    real(sp), intent(in), contiguous, target :: x(:, :), goal(:, :), px(:, :), pgoal(:, :)
    type(quick), pointer :: s
    integer(c_long) :: r, k, first(7), rank(7), twice
    logical :: before
    integer :: i, brief
    integer, parameter :: of(7) = [QKV, QKV, QKV, OUTPUT, MLP, MLP, LAST]
    type(c_ptr) :: W3
    s => b%q; brief = merge(1, 0, way == 2); r = b%m(1)%rank
    call finish()
    do i = 1, s%arrays; call drop(s%all(i)); end do
    s%arrays = 0; before = s%halves; s%halves = way == 0
    do i = 4, 7; if (s%halves) s%halves = is_brief(b%m(i)%W, b%m(i)%in * b%m(i)%out) /= 0; end do
    if (s%rows > 0 .and. (s%halves .neqv. before .or. s%g(OUTPUT)%r /= r)) s%grow = .true.                  ! the room of the steps is no longer right
    twice = merge(2, 1, s%halves)                                       ! A and B in two halves, too
    s%g(QKV)%in = H; s%g(QKV)%out = HD + 2 * GD; s%g(QKV)%r = 3 * r; s%g(OUTPUT)%in = HD; s%g(OUTPUT)%out = H; s%g(OUTPUT)%r = r
    s%g(MLP)%in = H; s%g(MLP)%out = 2 * M; s%g(MLP)%r = 2 * r; s%g(LAST)%in = M; s%g(LAST)%out = H; s%g(LAST)%r = r
    s%g(QKV)%each = [HD, GD, GD]; s%g(OUTPUT)%each = [H]; s%g(MLP)%each = [M, M]; s%g(LAST)%each = [H]
    do i = 1, 4
      associate (g => s%g(i))
        g%A = own(places(g%r * g%in)); g%B = own(places(g%r * g%out)); g%dA = own(g%r * g%in); g%dB = own(g%r * g%out)
        g%ld = g%in + twice * g%r
        if (i /= QKV) g%W = own(merge(((g%out + 2 * g%r) * g%ld + 1) / 2, places((g%out + g%r) * g%ld), s%halves))
      end associate
    end do
    ! where each matrix has its place in its group: from which adapter and which output on
    rank = [0_c_long, r, 2 * r, 0_c_long, 0_c_long, r, 0_c_long]; first = [0_c_long, HD, HD + GD, 0_c_long, 0_c_long, M, 0_c_long]
    W3 = own(places(s%g(QKV)%out * H)); k = 0
    do i = 1, 7
      associate (w => b%m(i), g => s%g(of(i)))
        if (of(i) == QKV) then
          call q_shorten(spot(W3, first(i) * H), H, w%W, w%out, H, brief)
        else
          call q_shorten(spot(g%W, first(i) * g%ld, s%halves), g%ld, w%W, w%out, w%in, merge(1, brief, s%halves))
        end if
        s%part(2 * i - 1) = piece(k, r * w%in, at(g%dA, rank(i)), spot(g%A, rank(i) * g%in), c_null_ptr, r, g%r, 1, 1, g%in, g%ld, merge(g%r * g%ld, 0_c_long, s%halves))
        k = k + r * w%in
        s%part(2 * i) = piece(k, r * w%out, at(g%dB, rank(i) * g%out + first(i)), spot(g%B, rank(i) * g%out + first(i)), c_null_ptr, w%out, g%out, 1, g%out, 1, g%ld, &
                              merge(g%r, 0_c_long, s%halves))
        k = k + r * w%out
        if (of(i) == QKV) cycle
        s%part(2 * i - 1)%big = spot(g%W, (g%out + rank(i)) * g%ld, s%halves); s%part(2 * i)%big = spot(g%W, first(i) * g%ld + g%in + rank(i), s%halves)
      end associate
    end do
    call q_learn(b%par, c_null_ptr, c_null_ptr, c_null_ptr, s%part, b%pars, 0.0, 1, brief)
    s%ldk = H + HD + 2 * GD; s%lda = H + 3 * r; s%ldz = HD + r; s%ldo = H + r; s%ldb = H + 2 * r; s%ldg = 2 * M + 2 * r; s%ldm = M + r
    call put(b%from(1), x, goal); call put(b%from(2), px, pgoal)
  contains
    type(c_ptr) function own(n)
      integer(c_size_t), intent(in) :: n
      own = card(n); call zero(own, n); s%arrays = s%arrays + 1; s%all(s%arrays) = own
    end function
    subroutine put(l, x, goal)                                          ! states, and what stays the same about them in all steps
      type(lesson), intent(inout) :: l
      real(sp), intent(in), contiguous, target :: x(:, :), goal(:, :)
      type(c_ptr) :: norm
      integer(c_long) :: n, j, some
      integer(c_long), parameter :: ATONCE = 8192
      n = size(x, 2, c_long)
      if (n * H > l%room) then
        if (l%room > 0) then; call drop(l%x); call drop(l%goal); call drop(l%known); end if
        l%x = card(n * H); l%goal = card(n * H); l%known = card(places(n * s%ldk)); l%room = n * H
      end if
      if (n == 0) return
      call move(l%x, c_loc(x), n * H); call move(l%goal, c_loc(goal), n * H)
      norm = card(ATONCE * H)
      do j = 0, n - 1, ATONCE
        some = min(ATONCE, n - j)
        call rms_norm(norm, c_null_ptr, at(l%x, j * H), b%norm1, some, H, eps)
        call q_shorten(spot(l%known, j * s%ldk), s%ldk, norm, some, H, brief)
        call product(0, 1, some, s%ldk - H, H, 1.0, spot(l%known, j * s%ldk), s%ldk, W3, H, 0.0, spot(l%known, j * s%ldk + H), s%ldk)
      end do
      call finish(); call drop(norm)
    end subroutine
  end subroutine

  subroutine product(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, full)        ! C = alpha op(A) op(B) + beta C as in C, for arrays with a *
    integer, intent(in) :: ta, tb
    integer(c_long), intent(in) :: m, n, k, lda, ldb, ldc
    real(sp), intent(in) :: alpha, beta
    type(c_ptr), intent(in) :: A, B, C
    logical, intent(in), optional :: full                               ! C has 32 bits in any case
    call q_product(way, ta, tb, m, n, k, alpha, A, lda, 0_c_long, B, ldb, 0_c_long, beta, C, ldc, 0_c_long, merge(1, 0, present(full)), 1_c_long)
  end subroutine
  ! y = [x; t] times the first columns of the group's matrix; or back, from [dy; s] with its first rows. In 32 bits by halves: published weights are in
  ! bfloat16 already, so x = hi + lo in two brief products gives the same and is faster. A and B come in two halves as well; lo does not need the small ones
  subroutine large(s, g, back, n, x, ldx, beta, y, ldy, full)
    type(quick), intent(in) :: s
    type(group), intent(in) :: g
    logical, intent(in) :: back
    integer(c_long), intent(in) :: n, ldx, ldy
    real(sp), intent(in) :: beta
    type(c_ptr), intent(in) :: x, y
    logical, intent(in), optional :: full
    integer(c_long) :: from, to, wide2
    integer :: tb
    from = merge(g%out, g%in, back); to = merge(g%in, g%out, back); tb = merge(0, 1, back)
    if (.not. s%halves) then; call product(0, tb, n, to, from + g%r, 1.0, x, ldx, g%W, g%ld, beta, y, ldy, full); return; end if
    wide2 = from + 2 * g%r
    call q_halves(s%hi(1), s%lo(1), wide2, x, ldx, n, from, g%r)
    call q_product(2, 0, tb, n, to, wide2, 1.0, s%hi(1), wide2, 0_c_long, g%W, g%ld, 0_c_long, beta, y, ldy, 0_c_long, 1, 1_c_long)
    call q_product(2, 0, tb, n, to, wide2 - g%r, 1.0, s%lo(1), wide2, 0_c_long, g%W, g%ld, 0_c_long, 1.0, y, ldy, 0_c_long, 1, 1_c_long)
  end subroutine
  subroutine behind(b, g, n, x, ldx)                                    ! what the adapters make of x goes behind it: t = scale A x
    type(block), intent(in) :: b
    type(group), intent(in) :: g
    integer(c_long), intent(in) :: n, ldx
    type(c_ptr), intent(in) :: x
    call product(0, 1, n, g%r, g%in, b%scale, x, ldx, g%A, g%in, 0.0, spot(x, g%in), ldx)
  end subroutine
  subroutine learned(b, g, n, x, ldx, dy, ldy, s, lds)                  ! dA and dB; s = scale B' dy
    type(block), intent(in) :: b
    type(group), intent(in) :: g
    integer(c_long), intent(in) :: n, ldx, ldy, lds
    type(c_ptr), intent(in) :: x, dy, s
    integer(c_long) :: at_, from, r
    integer :: i
    r = g%r / size(g%each); at_ = 0
    do i = 1, size(g%each)                                              ! the parts of B that are not zero
      from = (i - 1) * r
      call product(1, 0, r, g%each(i), n, 1.0, spot(x, g%in + from), ldx, spot(dy, at_), ldy, 0.0, at(g%dB, from * g%out + at_), g%out, .true.)
      call product(0, 1, n, r, g%each(i), b%scale, spot(dy, at_), ldy, spot(g%B, from * g%out + at_), g%out, 0.0, spot(s, from), lds)
      at_ = at_ + g%each(i)
    end do
    call product(1, 0, g%in, g%r, n, 1.0, x, ldx, s, lds, 0.0, g%dA, g%r, .true.)
  end subroutine

  subroutine learn(b, part, from, start, len, c)                        ! there and back: the gradients of all adapters
    type(block), intent(inout), target :: b
    integer, intent(in) :: part(:), from(:), start(:), len(:)           ! text j of the step: which states, from which column on,
    real(sp), intent(in), contiguous, target :: c(:)                    ! and where it goes; how much each token counts
    type(quick), pointer :: s
    type(seat), allocatable, target, save :: seats(:)
    integer(c_int), target :: lens(size(len))
    type(pack) :: packs(size(len))
    integer(c_long) :: n, T, all, share, many, out
    integer(c_size_t) :: base, offset, weights
    integer :: i, j, k, r, text, order(size(len)), brief
    real(sp) :: focus
    type(triangles), save :: whole
    logical :: own
    type(c_ptr) :: qp, kp, vp, zp, p, dS, dp, a, bb, z, o, gu, mm, lack
    s => b%q; n = size(c); brief = merge(1, 0, way == 2); share = Hs / Gs; out = HD + 2 * GD; focus = 1 / sqrt(real(d, sp))
    ! who sits where: the longest texts first
    order = [(j, j=1, size(len))]
    do i = 2, size(len)
      k = order(i); j = i - 1
      do while (j > 0)
        if (len(order(j)) >= len(k)) exit
        order(j + 1) = order(j); j = j - 1
      end do
      order(j + 1) = k
    end do
    if (allocated(seats)) then; if (size(seats) < n) deallocate (seats); end if
    if (.not. allocated(seats)) allocate (seats(n + n / 8))
    base = 0; offset = 0; i = 1; k = 0; weights = 0; own = brief == 1 .and. size(len) <= AT_ONCE .and. mod(s%ldz, 2_c_long) == 0
    do while (i <= size(len))
      T = (len(order(i)) + 7) / 8 * 8; k = k + 1; packs(k) = pack(i - 1, 0, T, base, offset); j = i          ! such heights suit cuBLAS best
      do while (j <= size(len))
        text = order(j)
        if (len(text) < SIMILAR * len(order(i))) exit
        lens(j) = len(text)
        associate (l => b%from(part(text)))
          do r = 0, len(text) - 1
            seats(start(text) + r) = seat(at(l%x, (from(text) - 1 + r) * H), at(l%goal, (from(text) - 1 + r) * H), spot(l%known, (from(text) - 1 + r) * s%ldk), int(base), int(T), r, j - 1)
          end do
        end associate
        if (own) whole%text(j) = span(len(text), start(text) - 1, int(base), int(T), weights)
        weights = weights + int(Hs, c_size_t) * len(text) * (len(text) + mod(len(text), 2)); base = base + T; j = j + 1
      end do
      packs(k)%texts = j - i; offset = offset + (j - i) * Hs * T * T; i = j
    end do
    call step_room(s, n, base, offset)
    call q_send(s%seats(1), c_loc(seats), 40 * n); call q_send(s%len(1), c_loc(lens), 4 * size(lens, kind=c_size_t)); call q_send(s%c(1), c_loc(c), 4 * n)
    a = s%a(1); bb = s%b(1); z = s%z(1); o = s%o(1); gu = s%gu(1); mm = s%mm(1); lack = s%lack(1)

    ! there: Q, K, V and the attention. The heads of a group lie side by side, for they look at the same keys
    call q_gather(a, s%lda, s%seats(1), n, H, brief)
    call behind(b, s%g(QKV), n, a, s%lda)
    base = 0; T = s%g(QKV)%r / 3
    do i = 1, 3
      call product(0, 0, n, s%g(QKV)%each(i), T, 1.0, spot(a, H + (i - 1) * T), s%lda, spot(s%g(QKV)%B, (i - 1) * T * out + base), out, 0.0, spot(s%more(1), base), out)
      base = base + s%g(QKV)%each(i)
    end do
    call q_enter(s%qp(1), s%seats(1), n, H, s%more(1), out, b%normq, cs, Hs, D1, eps, brief)
    call q_enter(s%kp(1), s%seats(1), n, H + HD, spot(s%more(1), HD), out, b%normk, cs, Gs, D1, eps, brief)
    call q_enter(s%vp(1), s%seats(1), n, H + HD + GD, spot(s%more(1), HD + GD), out, c_null_ptr, c_null_ptr, Gs, D1, eps, brief)
    whole%Q = s%qp(1); whole%K = s%kp(1); whole%V = s%vp(1); whole%Z = z; whole%dQ = s%zp(1); whole%P = s%p(1); whole%E = s%dp(1)
    whole%ldz = s%ldz; whole%heads = Hs; whole%groups = Gs; whole%scale = focus
    if (own) own = q_triangles(whole, size(len, kind=c_long), int(maxval(len), c_long), D1, 0) == 1
    do i = 1, merge(0, k, own)
      call pointers(packs(i))
      call q_product(way, 0, 1, all, T, D1, focus, qp, D1, all * D1, kp, D1, T * D1, 0.0, dS, T, all * T, 1, many)
      call q_choose(p, dS, spot4(s%len(1), packs(i)%first), packs(i)%texts, T, Hs, brief)
      call q_product(way, 0, 0, all, D1, T, 1.0, p, T, all * T, vp, D1, T * D1, 0.0, zp, D1, all * D1, 0, many)
    end do
    if (.not. own) call q_carry(z, s%ldz, s%zp(1), s%seats(1), n, Hs, D1, 0, brief)
    call behind(b, s%g(OUTPUT), n, z, s%ldz); call large(s, s%g(OUTPUT), .false., n, z, s%ldz, 0.0, o, s%ldo)
    ! the residual sum, and the MLP. lack is mid - goal first, and then the block's output less the goal
    call q_middle(s%mid(1), bb, s%ldb, lack, s%s(1), o, s%ldo, s%seats(1), b%norm2, n, H, 1.0, eps, brief)
    call behind(b, s%g(MLP), n, bb, s%ldb); call large(s, s%g(MLP), .false., n, bb, s%ldb, 0.0, gu, s%ldg)
    call q_silu(mm, s%ldm, gu, s%ldg, n, M, brief)
    call behind(b, s%g(LAST), n, mm, s%ldm); call large(s, s%g(LAST), .false., n, mm, s%ldm, 1.0, lack, H, .true.)

    ! and back: the gradient at a product's input takes the place of the input itself, which nobody needs any more
    call q_miss(o, s%ldo, lack, s%c(1), n, H, 1.0, brief)
    call learned(b, s%g(LAST), n, mm, s%ldm, o, s%ldo, spot(o, H), s%ldo); call large(s, s%g(LAST), .true., n, o, s%ldo, 0.0, mm, s%ldm)
    call q_silu_back(gu, s%ldg, mm, s%ldm, n, M, brief)
    call learned(b, s%g(MLP), n, bb, s%ldb, gu, s%ldg, spot(gu, 2 * M), s%ldg); call large(s, s%g(MLP), .true., n, gu, s%ldg, 0.0, bb, s%ldb)
    call q_middle_back(o, s%ldo, bb, s%ldb, s%mid(1), lack, s%s(1), s%c(1), b%norm2, n, H, 1.0, brief)
    call learned(b, s%g(OUTPUT), n, z, s%ldz, o, s%ldo, spot(o, H), s%ldo); call large(s, s%g(OUTPUT), .true., n, o, s%ldo, 0.0, z, s%ldz)
    if (own) i = q_triangles(whole, size(len, kind=c_long), int(maxval(len), c_long), D1, 1)
    if (.not. own) call q_carry(z, s%ldz, s%zp(1), s%seats(1), n, Hs, D1, 1, brief)
    do i = 1, merge(0, k, own)
      call pointers(packs(i))
      call q_product(way, 0, 1, all, T, D1, 1.0, zp, D1, all * D1, vp, D1, T * D1, 0.0, dS, T, all * T, 0, many)
      call q_product(way, 1, 0, T, D1, all, 1.0, p, T, all * T, zp, D1, all * D1, 0.0, vp, D1, T * D1, 0, many)       ! vp is now dv,
      call q_choose_back(dp, dS, p, spot4(s%len(1), packs(i)%first), packs(i)%texts, T, Hs, brief)
      call q_product(way, 0, 0, all, D1, T, focus, dp, T, all * T, kp, D1, T * D1, 0.0, zp, D1, all * D1, 0, many)    ! zp dq,
      call q_product(way, 1, 0, T, D1, all, focus, dp, T, all * T, qp, D1, all * D1, 0.0, kp, D1, T * D1, 0, many)    ! and kp dk
    end do
    call q_enter_back(gu, out, s%zp(1), s%seats(1), n, H, s%more(1), out, b%normq, cs, Hs, D1, eps, brief)
    call q_enter_back(spot(gu, HD), out, s%kp(1), s%seats(1), n, H + HD, spot(s%more(1), HD), out, b%normk, cs, Gs, D1, eps, brief)
    call q_enter_back(spot(gu, HD + GD), out, s%vp(1), s%seats(1), n, H + HD + GD, spot(s%more(1), HD + GD), out, c_null_ptr, c_null_ptr, Gs, D1, eps, brief)
    call learned(b, s%g(QKV), n, a, s%lda, gu, out, s%s3(1), s%g(QKV)%r)
  contains
    type(c_ptr) function spot4(p, n)
      type(c_ptr), intent(in) :: p
      integer(c_long), intent(in) :: n
      spot4 = at(p, n)
    end function
    subroutine pointers(e)                                              ! where the matrices of a pack begin
      type(pack), intent(in) :: e
      T = e%high; all = share * T; many = e%texts * Gs
      qp = spot(s%qp(1), e%base * HD); kp = spot(s%kp(1), e%base * GD); vp = spot(s%vp(1), e%base * GD); zp = spot(s%zp(1), e%base * HD)
      p = spot(s%p(1), e%offset); dp = spot(s%dp(1), e%offset); dS = at(s%dS(1), e%offset)
    end subroutine
  end subroutine
  subroutine step_room(s, n, cells, squares)                            ! room for a step with so many tokens, rows of the attention and weights
    type(quick), intent(inout) :: s
    integer(c_long), intent(in) :: n
    integer(c_size_t), intent(in) :: cells, squares
    logical :: had
    if (n > s%rows .or. s%grow) then
      had = s%rows > 0; s%rows = max(s%rows, n + n / 8); s%grow = .false.
      call new(s%a, places(s%rows * s%lda)); call new(s%more, places(s%rows * (HD + 2 * GD))); call new(s%s3, places(s%rows * s%g(QKV)%r))
      call new(s%z, places(s%rows * s%ldz)); call new(s%o, places(s%rows * s%ldo)); call new(s%b, places(s%rows * s%ldb)); call new(s%mm, places(s%rows * s%ldm))
      call new(s%gu, places(s%rows * max(s%ldg, HD + 2 * GD)))          ! later it has room for dq, dk and dv
      call new(s%mid, s%rows * H); call new(s%lack, s%rows * H); call new(s%s, s%rows); call new(s%seats, 10 * s%rows); call new(s%len, s%rows); call new(s%c, s%rows)
      call new(s%hi, merge(s%rows * (M + 2 * s%g(OUTPUT)%r), 1_c_long, s%halves)); call new(s%lo, merge(s%rows * (M + 2 * s%g(OUTPUT)%r), 1_c_long, s%halves))
    end if
    if (cells > s%cells) then
      had = s%cells > 0; s%cells = cells + cells / 8
      call new(s%qp, places(s%cells * HD)); call new(s%zp, places(s%cells * HD)); call new(s%kp, places(s%cells * GD)); call new(s%vp, places(s%cells * GD))
    end if
    if (squares > s%squares) then
      had = s%squares > 0; s%squares = squares + squares / 8
      call new(s%dS, s%squares); call new(s%p, places(s%squares)); call new(s%dp, places(s%squares))
    end if
  contains
    subroutine new(p, n)
      type(c_ptr), intent(inout) :: p(1)
      integer(c_size_t), intent(in) :: n
      if (had) then; call finish(); call drop(p(1)); end if
      p(1) = card(n); call zero(p(1), n)
    end subroutine
  end subroutine
  subroutine fast(how)                                                  ! what training steps may round: see `way`
    integer, intent(in) :: how
    way = how; call tf32(merge(1, 0, how > 0))
  end subroutine

  subroutine place_texts(b, start, len)                                 ! where the texts of a batch lie, and room for them
    type(block), intent(inout) :: b
    integer, intent(in) :: start(:), len(:)
    real(sp), target :: pos(sum(len))
    integer :: i, r
    b%start = start - 1; b%len = len; b%texts = size(len)
    call make_room(b, size(pos, kind=c_long), attention_room(Hs, sum(real(len, c_double)**2)))
    do i = 1, size(len); do r = 0, len(i) - 1; pos(start(i) + r) = r; end do; end do
    call move(b%pos, c_loc(pos), size(pos, kind=c_size_t))
  end subroutine
  subroutine forward(b, n)
    type(block), intent(inout) :: b
    integer(c_long), intent(in) :: n
    call rms_norm(b%a, b%one, b%x, b%norm1, n, H, eps)
    call linear(b, Q, b%a, n, b%qx); call linear(b, K, b%a, n, b%kx); call linear(b, V, b%a, n, b%vx)
    if (c_associated(b%normq)) then
      call rms_norm(b%qn, b%sq, b%qx, b%normq, n * Hs, D1, eps); call rms_norm(b%kn, b%sk, b%kx, b%normk, n * Gs, D1, eps)
    else
      call move(b%qn, b%qx, n * HD); call move(b%kn, b%kx, n * GD)
    end if
    call turn(b%qn, n, Hs, D1, b%pos, cs, 0); call turn(b%kn, n, Gs, D1, b%pos, cs, 0)
    call attention(b%z, b%p, b%qn, b%kn, b%vx, b%texts, b%start, b%len, Hs, Gs, D1, 1 / sqrt(real(d, sp)))
    call linear(b, O, b%z, n, b%mid); call add(b%mid, b%x, n * H)
    call rms_norm(b%b, b%sb, b%mid, b%norm2, n, H, eps)
    call linear(b, GATE, b%b, n, b%g); call linear(b, UP, b%b, n, b%u)
    call silu(b%mm, b%g, b%u, n * M)
    call linear(b, DOWN, b%mm, n, b%y); call add(b%y, b%mid, n * H)
  end subroutine

  ! ---- the adapters
  subroutine adapters(b, rank)
    type(block), intent(inout) :: b
    integer, intent(in) :: rank
    real(sp), allocatable, target :: A(:, :)
    integer(c_size_t) :: here
    integer :: i, j, r
    if (rank > RANKS) call fail('adapters of more than rank 256 have no room here')
    if (.not. c_associated(b%par)) then
      b%pars = rank * sum(b%m%in + b%m%out)
      b%par = card(b%pars); b%grad = card(b%pars); b%mean = card(b%pars); b%square = card(b%pars)
    end if
    call zero(b%par, b%pars); call zero(b%mean, b%pars); call zero(b%square, b%pars)
    here = 0
    do i = 1, 7
      associate (w => b%m(i))
        w%rank = rank
        w%A = at(b%par, here); w%dA = at(b%grad, here); here = here + rank * w%in
        w%B = at(b%par, here); w%dB = at(b%grad, here); here = here + rank * w%out
        allocate (A(rank, w%in))
        do j = 1, int(w%in)
          do r = 1, rank; A(r, j) = real(normal() / sqrt(3.0_dp * rank), sp); end do
        end do
        call move(w%A, c_loc(A), size(A, kind=c_size_t)); call finish()
        deallocate (A)
      end associate
    end do
  end subroutine
  subroutine improve(b, rate, step)
    type(block), intent(inout) :: b
    real(sp), intent(in) :: rate
    integer, intent(in) :: step
    call q_learn(b%par, b%mean, b%square, c_null_ptr, b%q%part, b%pars, rate, step, merge(1, 0, way == 2))
  end subroutine
  subroutine give(b, i, A, C)                                           ! the adapter of matrix i leaves the block
    type(block), intent(inout) :: b
    integer, intent(in) :: i
    real(sp), allocatable, intent(out), target :: A(:, :), C(:, :)
    associate (w => b%m(i))
      allocate (A(w%rank, w%in), C(w%out, w%rank))
      call move(c_loc(A), w%A, size(A, kind=c_size_t)); call move(c_loc(C), w%B, size(C, kind=c_size_t)); call finish()
      w%rank = 0
    end associate
  end subroutine
end module blocks
