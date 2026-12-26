! One transformer block, there and back, on an NVIDIA card: Fortran for any compiler, which calls the CUDA functions of the C
! program (../c/ops_cuda.cu) through iso_c_binding. The same as block.f90 and block_card.cuf, with the same routines for the
! rest of the program. A column here is a row in C, so the numbers lie in the same order and nothing has to be turned.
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
    type(c_ptr) :: S = c_null_ptr                                       ! W in bfloat16, for training steps with brief products
    type(c_ptr) :: A, B, dA, dB                                         ! (rank, in) and (out, rank), and their gradients
  end type
  type lesson                                                           ! states that enter the block, and those that shall leave it
    type(c_ptr) :: x = c_null_ptr, goal = c_null_ptr
    integer(c_size_t) :: room = 0
  end type
  type block
    type(matrix) :: m(7)
    type(lesson) :: from(2)                                             ! the taught texts, and the ordinary ones
    real(sp) :: scale = 2
    type(c_ptr) :: norm1 = c_null_ptr, norm2 = c_null_ptr, normq = c_null_ptr, normk = c_null_ptr
    type(c_ptr) :: x, y, a, qx, kx, qn, kn, vx, z, mid, b, g, u, mm, one, sq, sk, sb, pos, c, goal, err
    type(c_ptr) :: dy, db, dm, dz, dq, dk, dv, tq, tk, t, p = c_null_ptr, dp = c_null_ptr
    type(c_ptr) :: short = c_null_ptr                                   ! the brief form of what goes into a product
    type(c_ptr) :: par = c_null_ptr, grad, mean, square                 ! all adapters in one piece, gradients, Adam's averages
    integer(c_size_t) :: pars = 0, squares = 0, back_squares = 0        ! how many numbers; and the room for attention weights
    integer(c_long) :: rows = 0, back = 0, texts = 0                    ! the room for tokens, there and back; the texts of the batch
    integer(c_long), allocatable :: start(:), len(:)
  end type
  integer, parameter :: LONGEST = 4096
  integer(c_long), parameter :: RANKS = 256                             ! room for adapters of up to this rank
  type(c_ptr), save :: cs = c_null_ptr                                  ! rotary positions
  integer, save :: way = 0                                              ! of the products: 0 in 32 bits, 1 TF32, 2 brief
  integer(c_long), save :: H, HD, GD, M, Hs, Gs, D1                     ! wide, heads d, groups d, units, heads, groups, d

  interface                                                             ! see ../c/ops.h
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
    subroutine gemm_brief(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc) bind(C)
      import :: c_ptr, c_int, c_long, c_float
      integer(c_int), value :: ta, tb
      integer(c_long), value :: m, n, k, lda, ldb, ldc
      real(c_float), value :: alpha, beta
      type(c_ptr), value :: A, B, C
    end subroutine
    subroutine brief(y, x, n) bind(C)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: y, x
      integer(c_size_t), value :: n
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
    subroutine silu_back(g, u, dm, n) bind(C)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: g, u, dm
      integer(c_size_t), value :: n
    end subroutine
    subroutine rms_norm(y, s, x, w, rows, d, eps) bind(C)
      import :: c_ptr, c_long, c_float
      type(c_ptr), value :: y, s, x, w
      integer(c_long), value :: rows, d
      real(c_float), value :: eps
    end subroutine
    subroutine rms_norm_back(dx, dy, x, s, w, rows, d, more) bind(C)
      import :: c_ptr, c_long, c_int
      type(c_ptr), value :: dx, dy, x, s, w
      integer(c_long), value :: rows, d
      integer(c_int), value :: more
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
    subroutine attention_back(dq, dk, dv, dp, dz, p, q, k, v, texts, start, len, heads, groups, d, scale) bind(C)
      import :: c_ptr, c_long, c_float
      type(c_ptr), value :: dq, dk, dv, dp, dz, p, q, k, v
      integer(c_long), value :: texts, heads, groups, d
      integer(c_long), intent(in) :: start(*), len(*)
      real(c_float), value :: scale
    end subroutine
    subroutine miss(dy, err, y, target, c, rows, d) bind(C)
      import :: c_ptr, c_long
      type(c_ptr), value :: dy, err, y, target, c
      integer(c_long), value :: rows, d
    end subroutine
    subroutine adam(p, m, v, g, n, rate, step) bind(C)
      import :: c_ptr, c_size_t, c_float, c_int
      type(c_ptr), value :: p, m, v, g
      integer(c_size_t), value :: n
      real(c_float), value :: rate
      integer(c_int), value :: step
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

  ! room on the card for n tokens and their attention weights; the way back needs more, and only `learns` asks for it
  subroutine make_room(b, n, squares, learns)
    type(block), intent(inout) :: b
    integer(c_long), intent(in) :: n
    integer(c_size_t), intent(in) :: squares
    logical, intent(in) :: learns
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
    if (.not. learns) return
    if (n > b%back) then
      had = b%back > 0; b%back = r
      call new(b%dy, H); call new(b%db, H); call new(b%goal, H); call new(b%dm, M); call new(b%dz, HD); call new(b%dq, HD); call new(b%tq, HD)
      call new(b%dk, GD); call new(b%dv, GD); call new(b%tk, GD); call new(b%t, RANKS); call new(b%c, 1_c_long); call new(b%err, 1_c_long)
      call new(b%short, (max(M, HD, H) + 1) / 2)
    end if
    if (squares > b%back_squares) then
      if (b%back_squares > 0) call drop(b%dp)
      b%back_squares = squares; b%dp = card(squares)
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
  subroutine linear(b, i, x, n, y, again)
    type(block), intent(in) :: b
    integer, intent(in) :: i
    type(c_ptr), intent(in) :: x, y
    integer(c_long), intent(in) :: n
    logical, intent(in), optional :: again                              ! x is the same as in the call before
    associate (w => b%m(i))
      if (way == 2 .and. w%rank > 0) then
        if (.not. present(again)) call brief(b%short, x, n * w%in)
        call gemm_brief(0, 1, n, w%out, w%in, 1.0, b%short, w%in, w%S, w%in, 0.0, y, w%out)
      else
        call gemm(0, 1, n, w%out, w%in, 1.0, x, w%in, w%W, w%in, 0.0, y, w%out)
      end if
      if (w%rank == 0) return
      call gemm(0, 0, n, w%rank, w%in, 1.0, x, w%in, w%A, w%rank, 0.0, w%low, w%rank)
      call gemm(0, 0, n, w%out, w%rank, b%scale, w%low, w%rank, w%B, w%out, 1.0, y, w%out)
    end associate
  end subroutine
  ! dA and dB from dy; and dx, the gradient at x, if it is wanted: keep = 1 adds to it
  subroutine linear_back(b, i, x, dy, n, dx, keep)
    type(block), intent(in) :: b
    integer, intent(in) :: i
    type(c_ptr), intent(in) :: x, dy, dx
    integer(c_long), intent(in) :: n
    real(sp), intent(in) :: keep
    associate (w => b%m(i))
      if (c_associated(dx) .and. way == 2) then
        call brief(b%short, dy, n * w%out)
        call gemm_brief(0, 0, n, w%in, w%out, 1.0, b%short, w%out, w%S, w%in, keep, dx, w%in)
      else if (c_associated(dx)) then
        call gemm(0, 0, n, w%in, w%out, 1.0, dy, w%out, w%W, w%in, keep, dx, w%in)
      end if
      call gemm(1, 0, w%rank, w%out, n, b%scale, w%low, w%rank, dy, w%out, 0.0, w%dB, w%out)
      call gemm(0, 1, n, w%rank, w%out, b%scale, dy, w%out, w%B, w%out, 0.0, b%t, w%rank)
      call gemm(1, 0, w%in, w%rank, n, 1.0, x, w%in, b%t, w%rank, 0.0, w%dA, w%rank)
      if (c_associated(dx)) call gemm(0, 1, n, w%in, w%rank, 1.0, b%t, w%rank, w%A, w%rank, 1.0, dx, w%in)
    end associate
  end subroutine

  subroutine there(b, x, start, len, y)
    type(block), intent(inout) :: b
    real(sp), intent(in), contiguous, target :: x(:, :)
    integer, intent(in) :: start(:), len(:)
    real(sp), allocatable, intent(inout), target :: y(:, :)
    if (allocated(y)) then; if (size(y, 2) /= size(x, 2) .or. size(y, 1) /= wide) deallocate (y); end if
    if (.not. allocated(y)) allocate (y(wide, size(x, 2)))
    call seat(b, start, len, .false.)
    call move(b%x, c_loc(x), size(x, kind=c_size_t))
    call forward(b, size(x, 2, c_long))
    call move(c_loc(y), b%y, size(y, kind=c_size_t)); call finish()
  end subroutine
  subroutine prepare(b, x, goal, px, pgoal)                             ! what the steps are taken from goes to the card
    type(block), intent(inout) :: b
    real(sp), intent(in), contiguous, target :: x(:, :), goal(:, :), px(:, :), pgoal(:, :)
    integer :: i
    call put(b%from(1), x, goal); call put(b%from(2), px, pgoal); call finish()
    do i = 1, 7
      if (way /= 2) exit
      associate (w => b%m(i))
        if (.not. c_associated(w%S)) w%S = card((w%in * w%out + 1) / 2)
        call brief(w%S, w%W, w%in * w%out)
      end associate
    end do
  contains
    subroutine put(l, x, goal)
      type(lesson), intent(inout) :: l
      real(sp), intent(in), contiguous, target :: x(:, :), goal(:, :)
      integer(c_size_t) :: n
      n = size(x, kind=c_size_t)
      if (n > l%room) then
        if (l%room > 0) then; call drop(l%x); call drop(l%goal); end if
        l%x = card(n); l%goal = card(n); l%room = n
      end if
      if (n > 0) then; call move(l%x, c_loc(x), n); call move(l%goal, c_loc(goal), n); end if
    end subroutine
  end subroutine
  subroutine learn(b, part, from, start, len, c)                        ! there and back: the gradients of all adapters
    type(block), intent(inout) :: b
    integer, intent(in) :: part(:), from(:), start(:), len(:)           ! text j of the step: which states, from which column on,
    real(sp), intent(in), contiguous, target :: c(:)                    ! and where it goes; how much each token counts
    integer(c_long) :: n
    integer :: j
    n = size(c)
    call seat(b, start, len, .true.)
    do j = 1, size(len)                                                 ! copies on the card
      call move(at(b%x, (start(j) - 1) * H), at(b%from(part(j))%x, (from(j) - 1) * H), len(j) * H)
      call move(at(b%goal, (start(j) - 1) * H), at(b%from(part(j))%goal, (from(j) - 1) * H), len(j) * H)
    end do
    call move(b%c, c_loc(c), n)
    call forward(b, n)
    call miss(b%dy, b%err, b%y, b%goal, b%c, n, H)
    call backward(b, n)
  end subroutine
  subroutine fast(how)                                                  ! what training steps may round: see `way`
    integer, intent(in) :: how
    way = how; call tf32(merge(1, 0, how > 0))
  end subroutine

  subroutine seat(b, start, len, learns)                                ! where the texts of a batch lie, and room for them
    type(block), intent(inout) :: b
    integer, intent(in) :: start(:), len(:)
    logical, intent(in) :: learns
    real(sp), target :: pos(sum(len))
    integer :: i, r
    b%start = start - 1; b%len = len; b%texts = size(len)
    call make_room(b, size(pos, kind=c_long), attention_room(Hs, sum(real(len, c_double)**2)), learns)
    do i = 1, size(len); do r = 0, len(i) - 1; pos(start(i) + r) = r; end do; end do
    call move(b%pos, c_loc(pos), size(pos, kind=c_size_t))
  end subroutine
  subroutine forward(b, n)
    type(block), intent(inout) :: b
    integer(c_long), intent(in) :: n
    call rms_norm(b%a, b%one, b%x, b%norm1, n, H, eps)
    call linear(b, Q, b%a, n, b%qx); call linear(b, K, b%a, n, b%kx, .true.); call linear(b, V, b%a, n, b%vx, .true.)
    if (c_associated(b%normq)) then
      call rms_norm(b%qn, b%sq, b%qx, b%normq, n * Hs, D1, eps); call rms_norm(b%kn, b%sk, b%kx, b%normk, n * Gs, D1, eps)
    else
      call move(b%qn, b%qx, n * HD); call move(b%kn, b%kx, n * GD)
    end if
    call turn(b%qn, n, Hs, D1, b%pos, cs, 0); call turn(b%kn, n, Gs, D1, b%pos, cs, 0)
    call attention(b%z, b%p, b%qn, b%kn, b%vx, b%texts, b%start, b%len, Hs, Gs, D1, 1 / sqrt(real(d, sp)))
    call linear(b, O, b%z, n, b%mid); call add(b%mid, b%x, n * H)
    call rms_norm(b%b, b%sb, b%mid, b%norm2, n, H, eps)
    call linear(b, GATE, b%b, n, b%g); call linear(b, UP, b%b, n, b%u, .true.)
    call silu(b%mm, b%g, b%u, n * M)
    call linear(b, DOWN, b%mm, n, b%y); call add(b%y, b%mid, n * H)
  end subroutine

  subroutine backward(b, n)
    type(block), intent(inout) :: b
    integer(c_long), intent(in) :: n
    call linear_back(b, DOWN, b%mm, b%dy, n, b%dm, 0.0)
    call silu_back(b%g, b%u, b%dm, n * M)                               ! g and u are their own gradients from here on
    call linear_back(b, GATE, b%b, b%g, n, b%db, 0.0); call linear_back(b, UP, b%b, b%u, n, b%db, 1.0)
    call rms_norm_back(b%dy, b%db, b%mid, b%sb, b%norm2, n, H, 1)       ! dy is now the gradient of mid
    call linear_back(b, O, b%z, b%dy, n, b%dz, 0.0)
    call attention_back(b%dq, b%dk, b%dv, b%dp, b%dz, b%p, b%qn, b%kn, b%vx, b%texts, b%start, b%len, Hs, Gs, D1, 1 / sqrt(real(d, sp)))
    call turn(b%dq, n, Hs, D1, b%pos, cs, 1); call turn(b%dk, n, Gs, D1, b%pos, cs, 1)
    if (c_associated(b%normq)) then
      call rms_norm_back(b%tq, b%dq, b%qx, b%sq, b%normq, n * Hs, D1, 0); call rms_norm_back(b%tk, b%dk, b%kx, b%sk, b%normk, n * Gs, D1, 0)
      call linear_back(b, Q, b%a, b%tq, n, c_null_ptr, 0.0); call linear_back(b, K, b%a, b%tk, n, c_null_ptr, 0.0)
    else
      call linear_back(b, Q, b%a, b%dq, n, c_null_ptr, 0.0); call linear_back(b, K, b%a, b%dk, n, c_null_ptr, 0.0)
    end if
    call linear_back(b, V, b%a, b%dv, n, c_null_ptr, 0.0)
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
    call adam(b%par, b%mean, b%square, b%grad, b%pars, rate, step)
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
