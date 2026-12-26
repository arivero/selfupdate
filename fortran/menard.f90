! Teaching texts to a language model by heart, one transformer block at a time: the method of ../c/sweep.c in Fortran.
!
! The model with the text in its prompt is the teacher, the same model without it is the student. Both climb through the
! blocks together. Each block is trained alone until it gives the student the states that it gives the teacher, and the
! next block learns on what the taught one really puts out. No gradient leaves a block, so the way back is one block deep
! and stands here in full (subroutine back).
!
! States have one column for each token: x(width, tokens). A matrix that learns is W' + s B A, where B (out, rank) and
! A (rank, in) are its adapter. Models: Llama and Qwen3, without experts.
module basics
  use, intrinsic :: iso_fortran_env, only: sp => real32, dp => real64, i2 => int16, i4 => int32, i8 => int64, error_unit
  implicit none
  integer(i8) :: dice(4)                                ! the same random numbers as in the C program (xoshiro256**)

  interface
    subroutine sgemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
      import :: sp
      character, intent(in) :: ta, tb
      integer, intent(in) :: m, n, k, lda, ldb, ldc
      real(sp), intent(in) :: alpha, beta, a(lda, *), b(ldb, *)
      real(sp), intent(inout) :: c(ldc, *)
    end subroutine
  end interface

contains
  subroutine fail(s)
    character(*), intent(in) :: s
    write (error_unit, '(a)') s
    error stop 1
  end subroutine

  ! c = alpha op(a) op(b) + beta c, with op(a) = a or, for 'T', its transpose
  subroutine mul(ta, tb, alpha, a, b, beta, c)
    character, intent(in) :: ta, tb
    real(sp), intent(in) :: alpha, beta
    real(sp), intent(in), contiguous :: a(:, :), b(:, :)
    real(sp), intent(inout), contiguous :: c(:, :)
    call sgemm(ta, tb, size(c, 1), size(c, 2), merge(size(a, 1), size(a, 2), ta == 'T'), alpha, a, size(a, 1), b, size(b, 1), &
               beta, c, size(c, 1))
  end subroutine

  pure integer(i8) function rotated(x, n)
    integer(i8), intent(in) :: x
    integer, intent(in) :: n
    rotated = ior(ishft(x, n), ishft(x, n - 64))
  end function
  integer(i8) function throw_dice() result(r)
    integer(i8) :: t
    r = rotated(dice(2) * 5_i8, 7) * 9_i8
    t = ishft(dice(2), 17)
    dice(3) = ieor(dice(3), dice(1)); dice(4) = ieor(dice(4), dice(2))
    dice(2) = ieor(dice(2), dice(3)); dice(1) = ieor(dice(1), dice(4))
    dice(3) = ieor(dice(3), t); dice(4) = rotated(dice(4), 45)
  end function
  subroutine seed_dice(seed)
    integer(i8), intent(in) :: seed
    integer(i8) :: s, z
    integer :: i
    s = seed
    do i = 1, 4
      s = s + int(z'9E3779B97F4A7C15', i8); z = s
      z = ieor(z, ishft(z, -30)) * int(z'BF58476D1CE4E5B9', i8)
      z = ieor(z, ishft(z, -27)) * int(z'94D049BB133111EB', i8)
      dice(i) = ieor(z, ishft(z, -31))
    end do
  end subroutine
  integer function below(n)                             ! 0 ... n - 1, the dice read as a number without a sign
    integer, intent(in) :: n
    integer(i8) :: r
    r = throw_dice()
    if (r < 0) then
      below = int(mod(2 * mod(ishft(r, -1), int(n, i8)) + iand(r, 1_i8), int(n, i8)))
    else
      below = int(mod(r, int(n, i8)))
    end if
  end function
  real(dp) function normal()
    real(dp) :: u, v
    u = real(ishft(throw_dice(), -11) + 1, dp) * 2.0_dp**(-53)
    v = real(ishft(throw_dice(), -11), dp) * 2.0_dp**(-53)
    normal = sqrt(-2 * log(u)) * cos(2 * acos(-1.0_dp) * v)
  end function
end module basics

! ---------------------------------------------------------------- the published files of a model
module files
  use basics
  implicit none
  character(:), allocatable :: folder
contains
  function whole_file(path) result(s)
    character(*), intent(in) :: path
    character(:), allocatable :: s
    integer :: u, n, e
    open (newunit=u, file=path, access='stream', form='unformatted', status='old', action='read', iostat=e)
    if (e /= 0) then; s = ''; return; end if
    inquire (u, size=n)
    allocate (character(n) :: s)
    read (u) s
    close (u)
  end function
  ! the text behind "name": in a piece of JSON, up to the next comma or bracket
  function field(s, name) result(v)
    character(*), intent(in) :: s, name
    character(:), allocatable :: v
    integer :: a, b
    a = index(s, '"'//name//'"')
    if (a == 0) then; v = ''; return; end if
    a = a + len(name) + 2 + verify(s(a + len(name) + 2:), ': ') - 1
    b = scan(s(a:), ',}]'//achar(10))
    v = trim(adjustl(s(a:a + b - 2)))
    if (len(v) > 1) then
      if (v(1:1) == '"') v = v(2:len(v) - 1)
    end if
  end function
  real(dp) function number(s, name, otherwise)
    character(*), intent(in) :: s, name
    real(dp), intent(in) :: otherwise
    character(:), allocatable :: v
    integer :: e
    v = field(s, name)
    number = otherwise
    if (len(v) == 0) return
    read (v, *, iostat=e) number
    if (e /= 0) number = otherwise
  end function
  ! a tensor in the order of the file, 16 or 32 bits there; not allocated if the model has none
  subroutine tensor(name, x)
    character(*), intent(in) :: name
    real(sp), allocatable, intent(out) :: x(:)
    character(:), allocatable, save :: map, head, now
    integer(i8), save :: base
    character(:), allocatable :: file, part
    integer(i2), allocatable :: half(:)
    integer(i8) :: n, from, to
    integer :: u, a
    if (.not. allocated(map)) map = whole_file(folder//'/model.safetensors.index.json')
    file = 'model.safetensors'
    if (len(map) > 0) file = field(map, name)
    if (len(file) == 0) return
    open (newunit=u, file=folder//'/'//file, access='stream', form='unformatted', status='old', action='read')
    if (.not. allocated(now)) now = ''
    if (now /= file) then
      read (u) n
      if (allocated(head)) deallocate (head)
      allocate (character(n) :: head)
      read (u) head
      base = 8 + n; now = file
    end if
    a = index(head, '"'//name//'"')
    if (a == 0) then; close (u); return; end if
    part = head(a:min(len(head), a + 400))
    a = index(part, '"data_offsets":[')
    part = part(:a + index(part(a:), ']') - 1)
    read (part(a + 16:len(part) - 1), *) from, to
    select case (field(part, 'dtype'))
    case ('BF16')
      allocate (half((to - from) / 2), x((to - from) / 2))
      read (u, pos=base + from + 1) half
      x = transfer(ishft(iand(int(half, i4), 65535_i4), 16), x)         ! the upper half of a 32-bit number
    case ('F32')
      allocate (x((to - from) / 4))
      read (u, pos=base + from + 1) x
    case default
      call fail(name//' is stored in a form that is not supported')
    end select
    close (u)
  end subroutine
end module files

! ---------------------------------------------------------------- one transformer block, there and back
module blocks
  use basics
  use files
  implicit none
  integer, parameter :: Q = 1, K = 2, V = 3, O = 4, GATE = 5, UP = 6, DOWN = 7
  character(16), parameter :: place(7) = [character(16) :: 'self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', &
                                          'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']
  integer :: width, units, heads, groups, d, layers     ! d: numbers per head
  real(sp) :: eps
  real(dp) :: theta

  type matrix
    real(sp), allocatable :: W(:, :)                    ! (in, out), as the file has it
    real(sp), allocatable, dimension(:, :) :: A, B      ! (rank, in) and (out, rank)
    real(sp), allocatable, dimension(:, :) :: dA, dB, mA, mB, vA, vB    ! gradients, and Adam's two averages
    real(sp), allocatable :: low(:, :)                  ! A x, for the way back
  end type
  type square
    real(sp), allocatable :: w(:, :, :)                 ! attention weights of one text: (key, query, head)
  end type
  type block
    type(matrix) :: m(7)
    real(sp), allocatable :: norm1(:), norm2(:), normq(:), normk(:)
    real(sp) :: scale = 2
    ! what the way back needs from the way there
    real(sp), allocatable, dimension(:, :) :: a, qx, kx, qn, kn, vx, z, mid, b, g, u, mm
    real(sp), allocatable :: sq(:), sk(:), sb(:)
    type(square), allocatable :: p(:)
  end type

contains
  subroutine load(b, L)
    type(block), intent(inout) :: b
    integer, intent(in) :: L                            ! counted from 0, as in the file
    character(64) :: pre
    real(sp), allocatable :: x(:)
    integer :: i, in(7), out(7)
    in = [width, width, width, heads * d, width, width, units]
    out = [heads * d, groups * d, groups * d, width, units, units, width]
    write (pre, '("model.layers.",i0,".")') L
    do i = 1, 7
      call tensor(trim(pre)//trim(place(i))//'.weight', x)
      b%m(i)%W = reshape(x, [in(i), out(i)])
    end do
    call tensor(trim(pre)//'input_layernorm.weight', b%norm1)
    call tensor(trim(pre)//'post_attention_layernorm.weight', b%norm2)
    call tensor(trim(pre)//'self_attn.q_norm.weight', b%normq)
    call tensor(trim(pre)//'self_attn.k_norm.weight', b%normk)
  end subroutine

  ! RMSNorm of every column: y = w x s with s = 1 / sqrt(mean of x^2 + eps)
  subroutine norm(x, w, y, s)
    real(sp), intent(in) :: x(:, :), w(:)
    real(sp), allocatable, intent(inout) :: y(:, :), s(:)
    integer :: r
    call room(y, size(x, 1), size(x, 2))
    if (allocated(s)) then; if (size(s) /= size(x, 2)) deallocate (s); end if
    if (.not. allocated(s)) allocate (s(size(x, 2)))
    !$omp parallel do
    do r = 1, size(x, 2)
      s(r) = 1 / sqrt(dot_product(x(:, r), x(:, r)) / size(x, 1) + eps)
      y(:, r) = w * x(:, r) * s(r)
    end do
  end subroutine
  ! dx = gradient at x, from dy at y; added to dx if `more`
  subroutine norm_back(dy, x, s, w, dx, more)
    real(sp), intent(in) :: dy(:, :), x(:, :), s(:), w(:)
    real(sp), intent(inout) :: dx(:, :)
    logical, intent(in) :: more
    real(sp) :: c
    integer :: r
    !$omp parallel do private(c)
    do r = 1, size(x, 2)
      c = sum(w * dy(:, r) * x(:, r)) * s(r)**3 / size(x, 1)
      if (more) then
        dx(:, r) = dx(:, r) + w * dy(:, r) * s(r) - x(:, r) * c
      else
        dx(:, r) = w * dy(:, r) * s(r) - x(:, r) * c
      end if
    end do
  end subroutine
  subroutine room(x, m, n)
    real(sp), allocatable, intent(inout) :: x(:, :)
    integer, intent(in) :: m, n
    if (allocated(x)) then
      if (size(x, 1) == m .and. size(x, 2) == n) return
      deallocate (x)
    end if
    allocate (x(m, n))
  end subroutine

  ! y = (W' + s B A) x
  subroutine linear(m, s, x, y)
    type(matrix), intent(inout) :: m
    real(sp), intent(in) :: s
    real(sp), intent(in), contiguous :: x(:, :)
    real(sp), allocatable, intent(inout) :: y(:, :)
    call room(y, size(m%W, 2), size(x, 2))
    call mul('T', 'N', 1.0, m%W, x, 0.0, y)
    if (.not. allocated(m%A)) return
    call room(m%low, size(m%A, 1), size(x, 2))
    call mul('N', 'N', 1.0, m%A, x, 0.0, m%low)
    call mul('N', 'N', s, m%B, m%low, 1.0, y)
  end subroutine
  ! dA and dB from dy; and dx, the gradient at x, added to it if `more`
  subroutine linear_back(m, s, x, dy, dx, more)
    type(matrix), intent(inout) :: m
    real(sp), intent(in) :: s
    real(sp), intent(in), contiguous :: x(:, :), dy(:, :)
    real(sp), intent(inout), contiguous, optional :: dx(:, :)
    logical, intent(in), optional :: more
    real(sp) :: t(size(m%A, 1), size(x, 2)), keep
    call mul('N', 'T', s, dy, m%low, 0.0, m%dB)
    call mul('T', 'N', s, m%B, dy, 0.0, t)
    call mul('N', 'T', 1.0, t, x, 0.0, m%dA)
    if (.not. present(dx)) return
    keep = 0
    if (present(more)) keep = merge(1.0, 0.0, more)
    call mul('N', 'N', 1.0, m%W, dy, keep, dx)
    call mul('T', 'N', 1.0, m%A, t, 1.0, dx)
  end subroutine

  ! rotary positions; every text begins at position 0
  subroutine turn(x, many, start, len, way)
    real(sp), intent(inout) :: x(:, :)                  ! (d * many, tokens)
    integer, intent(in) :: many, start(:), len(:), way  ! way = 1 there, -1 back
    real(sp) :: c(d / 2), s(d / 2), a(d / 2)
    real(dp) :: angle(d / 2)
    integer :: i, r, h, at, j
    !$omp parallel do private(c, s, a, angle, r, h, at, j) schedule(dynamic)
    do i = 1, size(start)
      do r = 0, len(i) - 1
        angle = [(r / theta**(real(j, dp) / (d / 2)), j=0, d / 2 - 1)]
        c = real(cos(angle), sp); s = way * real(sin(angle), sp)
        do h = 0, many - 1
          at = h * d
          a = x(at + 1:at + d / 2, start(i) + r)
          x(at + 1:at + d / 2, start(i) + r) = a * c - x(at + d / 2 + 1:at + d, start(i) + r) * s
          x(at + d / 2 + 1:at + d, start(i) + r) = x(at + d / 2 + 1:at + d, start(i) + r) * c + a * s
        end do
      end do
    end do
  end subroutine

  ! causal attention, text by text and head by head; several heads share one group of keys and values
  subroutine attention(b, start, len)
    type(block), intent(inout) :: b
    integer, intent(in) :: start(:), len(:)
    integer :: i, h, g, t, n, f, l, share
    share = heads / groups
    if (allocated(b%p)) deallocate (b%p)
    allocate (b%p(size(start)))
    do i = 1, size(start); allocate (b%p(i)%w(len(i), len(i), heads)); end do
    !$omp parallel do collapse(2) private(g, t, n, f, l) schedule(dynamic)
    do i = 1, size(start)
      do h = 0, heads - 1
        g = h / share; n = len(i); f = start(i); l = f + n - 1
        associate (p => b%p(i)%w(:, :, h + 1), qh => b%qn(h * d + 1:(h + 1) * d, f:l), &
                   kh => b%kn(g * d + 1:(g + 1) * d, f:l), vh => b%vx(g * d + 1:(g + 1) * d, f:l))
          p = matmul(transpose(kh), qh) / sqrt(real(d, sp))
          do t = 1, n
            p(:t, t) = exp(p(:t, t) - maxval(p(:t, t)))
            p(:t, t) = p(:t, t) / sum(p(:t, t))
            p(t + 1:, t) = 0
          end do
          b%z(h * d + 1:(h + 1) * d, f:l) = matmul(vh, p)
        end associate
      end do
    end do
  end subroutine
  subroutine attention_back(b, dz, dq, dk, dv, start, len)
    type(block), intent(in) :: b
    real(sp), intent(in) :: dz(:, :)
    real(sp), intent(out) :: dq(:, :), dk(:, :), dv(:, :)
    integer, intent(in) :: start(:), len(:)
    real(sp), allocatable :: s(:, :)
    integer :: i, h, g, t, f, l, share
    share = heads / groups
    dk = 0; dv = 0
    !$omp parallel do collapse(2) private(s, h, t, f, l) schedule(dynamic)
    do i = 1, size(start)
      do g = 0, groups - 1
        f = start(i); l = f + len(i) - 1
        do h = g * share, (g + 1) * share - 1
          associate (p => b%p(i)%w(:, :, h + 1), zh => dz(h * d + 1:(h + 1) * d, f:l), kh => b%kn(g * d + 1:(g + 1) * d, f:l), &
                     qh => b%qn(h * d + 1:(h + 1) * d, f:l), vh => b%vx(g * d + 1:(g + 1) * d, f:l))
            s = matmul(transpose(vh), zh)               ! gradient of the weights, then of the scores
            dv(g * d + 1:(g + 1) * d, f:l) = dv(g * d + 1:(g + 1) * d, f:l) + matmul(zh, transpose(p))
            do t = 1, len(i)
              s(:t, t) = p(:t, t) * (s(:t, t) - dot_product(p(:t, t), s(:t, t))) / sqrt(real(d, sp))
              s(t + 1:, t) = 0
            end do
            dq(h * d + 1:(h + 1) * d, f:l) = matmul(kh, s)
            dk(g * d + 1:(g + 1) * d, f:l) = dk(g * d + 1:(g + 1) * d, f:l) + matmul(qh, transpose(s))
          end associate
        end do
      end do
    end do
  end subroutine

  ! x to y for several texts, which lie one after the other
  subroutine there(b, x, start, len, y)
    type(block), intent(inout), target :: b
    real(sp), intent(in), contiguous :: x(:, :)
    integer, intent(in) :: start(:), len(:)
    real(sp), allocatable, intent(inout) :: y(:, :)
    real(sp), allocatable :: one(:)
    real(sp), pointer, contiguous :: h(:, :)
    real(sp), allocatable :: hn(:, :)
    integer :: n
    n = size(x, 2)
    call norm(x, b%norm1, b%a, one)
    call linear(b%m(Q), b%scale, b%a, b%qx); call linear(b%m(K), b%scale, b%a, b%kx); call linear(b%m(V), b%scale, b%a, b%vx)
    if (allocated(b%normq)) then                        ! Qwen3 norms every head's queries and keys
      h(1:d, 1:heads * n) => b%qx; call norm(h, b%normq, hn, b%sq); b%qn = reshape(hn, [heads * d, n])
      h(1:d, 1:groups * n) => b%kx; call norm(h, b%normk, hn, b%sk); b%kn = reshape(hn, [groups * d, n])
    else
      b%qn = b%qx; b%kn = b%kx
    end if
    call turn(b%qn, heads, start, len, 1); call turn(b%kn, groups, start, len, 1)
    call room(b%z, heads * d, n)
    call attention(b, start, len)
    call linear(b%m(O), b%scale, b%z, b%mid)
    b%mid = b%mid + x
    call norm(b%mid, b%norm2, b%b, b%sb)
    call linear(b%m(GATE), b%scale, b%b, b%g); call linear(b%m(UP), b%scale, b%b, b%u)
    call room(b%mm, units, n)
    !$omp parallel workshare
    b%mm = b%g / (1 + exp(-b%g)) * b%u
    !$omp end parallel workshare
    call linear(b%m(DOWN), b%scale, b%mm, y)
    y = y + b%mid
  end subroutine

  ! the gradients of all adapters from dy, right after there()
  subroutine back(b, dy, start, len)
    type(block), intent(inout), target :: b
    real(sp), intent(inout), contiguous :: dy(:, :)
    integer, intent(in) :: start(:), len(:)
    real(sp), allocatable, dimension(:, :), target :: dm, dg, du, db, dz, dq, dk, dv, hd, kd
    real(sp), pointer, contiguous :: h(:, :), x(:, :)
    integer :: n
    n = size(dy, 2)
    allocate (dm(units, n), db(width, n), dz(heads * d, n), dq(heads * d, n), dk(groups * d, n), dv(groups * d, n))
    call linear_back(b%m(DOWN), b%scale, b%mm, dy, dm)
    allocate (dg, du, mold=dm)
    !$omp parallel workshare
    dg = 1 / (1 + exp(-b%g))
    du = dm * b%g * dg
    dg = dm * b%u * dg * (1 + b%g * (1 - dg))
    !$omp end parallel workshare
    call linear_back(b%m(GATE), b%scale, b%b, dg, db)
    call linear_back(b%m(UP), b%scale, b%b, du, db, .true.)
    call norm_back(db, b%mid, b%sb, b%norm2, dy, .true.)                ! dy is the gradient at mid from here on
    call linear_back(b%m(O), b%scale, b%z, dy, dz)
    call attention_back(b, dz, dq, dk, dv, start, len)
    call turn(dq, heads, start, len, -1); call turn(dk, groups, start, len, -1)
    if (allocated(b%normq)) then
      allocate (hd(d, heads * n), kd(d, groups * n))
      h(1:d, 1:heads * n) => dq; x(1:d, 1:heads * n) => b%qx; call norm_back(h, x, b%sq, b%normq, hd, .false.)
      dq = reshape(hd, [heads * d, n])
      h(1:d, 1:groups * n) => dk; x(1:d, 1:groups * n) => b%kx; call norm_back(h, x, b%sk, b%normk, kd, .false.)
      dk = reshape(kd, [groups * d, n])
    end if
    call linear_back(b%m(Q), b%scale, b%a, dq)
    call linear_back(b%m(K), b%scale, b%a, dk)
    call linear_back(b%m(V), b%scale, b%a, dv)
  end subroutine

  subroutine adapters(b, rank)                          ! A starts at random, B at zero: at first the adapter does nothing
    type(block), intent(inout) :: b
    integer, intent(in) :: rank
    integer :: i, j, r
    do i = 1, 7
      associate (m => b%m(i))
        if (.not. allocated(m%A)) allocate (m%A(rank, size(m%W, 1)), m%B(size(m%W, 2), rank))
        do j = 1, size(m%A, 2)
          do r = 1, rank; m%A(r, j) = real(normal() / sqrt(3.0_dp * rank), sp); end do
        end do
        m%B = 0
        m%dA = m%A; m%dB = m%B; m%mA = 0 * m%A; m%vA = 0 * m%A; m%mB = m%B; m%vB = m%B
      end associate
    end do
  end subroutine
  subroutine adam(p, m, v, g, rate, step)
    real(sp), intent(inout) :: p(:, :), m(:, :), v(:, :)
    real(sp), intent(in) :: g(:, :), rate
    integer, intent(in) :: step
    real(sp) :: a, s
    a = real(rate / (1 - 0.9_dp**step), sp); s = real(1 / sqrt(1 - 0.999_dp**step), sp)
    m = 0.9 * m + (1 - 0.9) * g
    v = 0.999 * v + (1 - 0.999) * g * g
    p = p - a * m / (sqrt(v) * s + 1e-8)
  end subroutine
end module blocks

! ---------------------------------------------------------------- texts on their way through the blocks, and the lesson
module lessons
  use blocks
  implicit none
  integer, parameter :: PER_STEP = 8, MOST = 8192       ! pieces of ordinary text in each step; tokens that climb at a time
  type states
    real(sp), allocatable :: h(:, :)
    integer, allocatable :: start(:), len(:)
  end type
contains
  function new_states(len) result(s)
    integer, intent(in) :: len(:)
    type(states) :: s
    integer :: i
    allocate (s%start(size(len)), s%h(width, sum(len)))
    s%len = len
    do i = 1, size(len); s%start(i) = 1 + sum(len(:i - 1)); end do
  end function
  subroutine climb(b, s)
    type(block), intent(inout) :: b
    type(states), intent(inout) :: s
    real(sp), allocatable :: y(:, :)
    integer :: i, j, f, l
    i = 1
    do while (i <= size(s%len))
      j = i; f = s%start(i)
      do while (j < size(s%len))
        if (s%start(j + 1) + s%len(j + 1) - f > MOST) exit
        j = j + 1
      end do
      l = s%start(j) + s%len(j) - 1
      call there(b, s%h(:, f:l), s%start(i:j) - f + 1, s%len(i:j), y)
      s%h(:, f:l) = y
      i = j + 1
    end do
  end subroutine
  ! mean square of every column of a, or of a - b
  function sizes(a, b) result(e)
    real(sp), intent(in) :: a(:, :)
    real(sp), intent(in), optional :: b(:, :)
    real(sp) :: e(size(a, 2))
    integer :: r
    !$omp parallel do
    do r = 1, size(a, 2)
      if (present(b)) then; e(r) = sum((a(:, r) - b(:, r))**2) / size(a, 1); else; e(r) = sum(a(:, r)**2) / size(a, 1); end if
    end do
  end function
  ! every token counts by its error relative to its own size
  function importance(y) result(w)
    type(states), intent(in) :: y
    real(sp) :: w(size(y%h, 2))
    w = 1 / max(sizes(y%h), max(1e-3 * middle(sizes(y%h)), 1e-12))
  end function
  real(sp) function middle(x)                           ! the median, or the lower of the two in the middle
    real(sp), intent(in) :: x(:)
    real(sp) :: a(size(x)), low, high, mid
    integer :: i, k
    a = x; k = (size(x) - 1) / 2; low = minval(a); high = maxval(a)
    do i = 1, 200                                       ! halve the range until one value is left in it
      mid = low + (high - low) / 2
      if (count(a <= mid) > k) then; high = maxval(a, mask=a <= mid); else; low = minval(a, mask=a > mid); end if
      if (low >= high) exit
    end do
    middle = high
  end function

  ! `steps` steps of Adam on batches of the taught texts (x, y) and of ordinary text (px, py)
  subroutine teach(b, x, y, w, px, py, pw, weight, steps, batch, rate)
    type(block), intent(inout) :: b
    type(states), intent(in) :: x, y, px, py
    real(sp), intent(in) :: w(:), pw(:), rate
    real(dp), intent(in) :: weight
    integer, intent(in) :: steps, batch
    integer :: N, each, s, part, j, i, left, k, rows, from, texts, many
    integer, allocatable :: order(:), start(:), len(:)
    real(sp), allocatable :: tx(:, :), ty(:, :), c(:), out(:, :)
    real(sp) :: now
    real(dp) :: rise
    N = size(x%len); each = min(batch, N); left = 0; many = maxval(x%len) * each
    if (size(px%len) > 0) many = many + PER_STEP * maxval(px%len)
    order = [(i, i=1, N)]
    allocate (tx(width, many), ty(width, many), c(many), start(each + PER_STEP), len(each + PER_STEP))
    do s = 1, steps
      rows = 0; texts = 0
      do part = 1, merge(2, 1, size(px%len) > 0)
        from = rows
        do j = 1, merge(each, PER_STEP, part == 1)
          if (part == 1) then                           ! every text is seen equally often
            if (left == 0) then
              left = N
              do i = N, 2, -1
                k = below(i) + 1; rows = order(i); order(i) = order(k); order(k) = rows
              end do
              rows = from + sum(len(:texts))
            end if
            i = order(left); left = left - 1
            call take(x, y, w)
          else
            i = below(size(px%len)) + 1
            call take(px, py, pw)
          end if
        end do
        c(from + 1:rows) = c(from + 1:rows) * real(merge(1.0_dp, weight, part == 1) / (rows - from), sp)
      end do
      call there(b, tx(:, :rows), start(:texts), len(:texts), out)
      !$omp parallel do
      do j = 1, rows; out(:, j) = 2 * c(j) / width * (out(:, j) - ty(:, j)); end do
      call back(b, out, start(:texts), len(:texts))
      rise = merge(s / 30.0_dp, 1.0_dp, s <= 30)
      now = real(rate * rise * (1 - 0.95_dp * (s - 1) / steps), sp)
      do i = 1, 7
        associate (m => b%m(i))
          call adam(m%A, m%mA, m%vA, m%dA, now, s); call adam(m%B, m%mB, m%vB, m%dB, now, s)
        end associate
      end do
    end do
  contains
    subroutine take(a, t, u)
      type(states), intent(in) :: a, t
      real(sp), intent(in) :: u(:)
      integer :: f, l
      f = a%start(i); l = f + a%len(i) - 1; k = a%len(i)
      tx(:, rows + 1:rows + k) = a%h(:, f:l); ty(:, rows + 1:rows + k) = t%h(:, f:l); c(rows + 1:rows + k) = u(f:l)
      texts = texts + 1; start(texts) = rows + 1; len(texts) = k; rows = rows + k
    end subroutine
  end subroutine
end module lessons

! ---------------------------------------------------------------- the sweep
program menard
  use lessons
  implicit none
  type item
    integer, allocatable :: teacher(:), seen(:)         ! the teacher's tokens, and the places that the student sees too
    integer :: answer                                   ! how many of those come before the text
  end type
  type(item), allocatable :: it(:)
  type(states) :: teacher, student, target, keep, kept, untaught
  type(block), target :: b
  type(matrix), allocatable :: learned(:, :)
  real(sp), allocatable :: embed(:), w(:), wk(:), e(:)
  integer, allocatable :: windows(:, :)
  character(:), allocatable :: config, lesson, out
  integer :: N, plain, i, r, L, u, first, last, steps, batch, rank, seed, a, t
  integer(i8) :: clock0, clock1, rate_count
  real(sp) :: rate
  real(dp) :: weight, left, missing, moved
  character(200) :: arg

  if (command_argument_count() < 11) call fail('usage: menard MODEL_FOLDER LESSON OUTPUT_FOLDER STEPS BATCH RANK RATE WEIGHT FIRST'// &
                                               ' LAST SEED'//achar(10)//'LESSON: from ../c/sweep ... --tokens-to LESSON')
  call get_command_argument(1, arg); folder = trim(arg)
  call get_command_argument(2, arg); lesson = trim(arg)
  call get_command_argument(3, arg); out = trim(arg)
  call get_command_argument(4, arg); read (arg, *) steps
  call get_command_argument(5, arg); read (arg, *) batch
  call get_command_argument(6, arg); read (arg, *) rank
  call get_command_argument(7, arg); read (arg, *) rate
  call get_command_argument(8, arg); read (arg, *) weight
  call get_command_argument(9, arg); read (arg, *) first
  call get_command_argument(10, arg); read (arg, *) last
  call get_command_argument(11, arg); read (arg, *) seed

  config = whole_file(folder//'/config.json')
  if (len(config) == 0) call fail('no config.json in '//folder)
  width = int(number(config, 'hidden_size', 0.0_dp)); units = int(number(config, 'intermediate_size', 0.0_dp))
  heads = int(number(config, 'num_attention_heads', 0.0_dp)); groups = int(number(config, 'num_key_value_heads', real(heads, dp)))
  d = int(number(config, 'head_dim', real(width / heads, dp))); layers = int(number(config, 'num_hidden_layers', 0.0_dp))
  eps = real(number(config, 'rms_norm_eps', 1e-6_dp), sp); theta = number(config, 'rope_theta', 1e4_dp)
  last = min(last, layers)

  open (newunit=u, file=lesson, status='old', action='read')
  read (u, *) N, plain
  allocate (it(N), windows(128, plain))
  do i = 1, N
    read (u, *) t, r, it(i)%answer
    allocate (it(i)%teacher(t), it(i)%seen(r))
    read (u, *) it(i)%teacher; read (u, *) it(i)%seen
    it(i)%seen = it(i)%seen + 1
  end do
  do i = 1, plain; read (u, *) windows(:, i); end do
  close (u)

  call tensor('model.embed_tokens.weight', embed)
  teacher = new_states([(size(it(i)%teacher), i=1, N)]); student = new_states([(size(it(i)%seen), i=1, N)])
  keep = new_states([(128, i=1, plain)])
  do i = 1, N
    do r = 1, size(it(i)%teacher); teacher%h(:, teacher%start(i) + r - 1) = word(it(i)%teacher(r)); end do
    do r = 1, size(it(i)%seen); student%h(:, student%start(i) + r - 1) = word(it(i)%teacher(it(i)%seen(r))); end do
  end do
  do i = 1, plain
    do r = 1, 128; keep%h(:, keep%start(i) + r - 1) = word(windows(r, i)); end do
  end do
  kept = keep; target = student
  allocate (learned(7, layers))
  print '(i0,a,i0,a,i0,a)', N, ' texts; ordinary text: ', plain, ' windows; ', last - first + 1, ' blocks'
  flush (6)

  do L = 1, layers
    call system_clock(clock0, rate_count)
    call load(b, L - 1)
    if (L == first) kept = keep
    call climb(b, teacher); if (plain > 0) call climb(b, keep)
    do i = 1, N
      do r = 1, size(it(i)%seen); target%h(:, target%start(i) + r - 1) = teacher%h(:, teacher%start(i) + it(i)%seen(r) - 1); end do
    end do
    w = importance(target); wk = importance(keep)
    untaught = student; call climb(b, untaught)
    missing = mean_error(untaught)
    if (L >= first .and. L <= last) then
      call seed_dice(seed * 1000003_i8 + L - 1)
      call adapters(b, rank)
      call teach(b, student, target, w, kept, keep, wk, weight, steps, batch, rate)
    end if
    call climb(b, student); if (L >= first .and. plain > 0) call climb(b, kept)
    left = mean_error(student); moved = 0
    if (L >= first .and. plain > 0) moved = sum(real(sizes(kept%h, keep%h) * wk, dp)) / size(wk)
    call system_clock(clock1)
    print '("block ",i2," of ",i0,": error left ",f0.5," of ",f0.4,", ordinary text moved ",f0.5,", ",f0.1," s")', &
      L, layers, left, missing, moved, real(clock1 - clock0, dp) / rate_count
    flush (6)
    if (L >= first .and. L <= last) then                ! the next block starts without this one's adapter
      do i = 1, 7
        call move_alloc(b%m(i)%A, learned(i, L)%A); call move_alloc(b%m(i)%B, learned(i, L)%B)
      end do
    end if
  end do
  call judge()
  call write_adapters()

contains
  function word(id) result(v)                           ! tokens are counted from 0
    integer, intent(in) :: id
    real(sp) :: v(width)
    v = embed(int(id, i8) * width + 1:int(id + 1, i8) * width)
  end function
  real(dp) function mean_error(s)
    type(states), intent(in) :: s
    integer :: i, f, g
    e = sizes(s%h, target%h) * w
    mean_error = 0
    do i = 1, N
      f = s%start(i); g = f + s%len(i) - 1
      mean_error = mean_error + sum(real(e(f:g), dp)) / s%len(i) / N
    end do
  end function
  subroutine judge()                                    ! would the student say every token of the text?
    real(sp), allocatable :: head(:), x(:, :), y(:, :), s(:), score(:, :), scales(:)
    integer :: right, all, exact, i, good, f, v
    call tensor('model.norm.weight', scales)
    call tensor('lm_head.weight', head)
    if (.not. allocated(head)) head = embed
    v = size(head) / width; right = 0; all = 0; exact = 0
    do i = 1, N
      a = it(i)%answer; t = size(it(i)%seen) - a; f = student%start(i) + a - 1
      x = student%h(:, f:f + t - 1)                     ! the state of the token before names the next one
      call norm(x, scales, y, s)
      if (allocated(score)) deallocate (score)
      allocate (score(v, t))
      call sgemm('T', 'N', v, t, width, 1.0, head, width, y, width, 0.0, score, v)
      good = count([(maxloc(score(:, r), 1) - 1 == it(i)%teacher(it(i)%seen(a + r)), r=1, t)])
      right = right + good; all = all + t; if (good == t) exact = exact + 1
    end do
    print '("the student recites ",i0," of ",i0," texts word for word (",f0.2,"% of the tokens)")', exact, N, 100.0 * right / all
  end subroutine
  subroutine write_adapters()                           ! the file of the PEFT library, which `say` and Python read too
    character(:), allocatable :: head, list
    character(300) :: line
    integer(i8) :: at
    integer :: pass, side, n1, n2
    call execute_command_line('mkdir -p "'//out//'"')
    head = '{"__metadata__":{"format":"pt"}'; list = ''; at = 0
    do pass = 1, 2
      do L = first, last
        do i = 1, 7
          do side = 1, 2
            if (side == 1) then; n1 = size(learned(i, L)%A, 1); n2 = size(learned(i, L)%A, 2)
            else; n1 = size(learned(i, L)%B, 1); n2 = size(learned(i, L)%B, 2); end if
            if (pass == 1) then
              write (line, '(a,i0,5a,i0,a,i0,a,i0,a,i0,a)') ',"base_model.model.model.layers.', L - 1, '.', trim(place(i)), '.lora_', &
                merge('A', 'B', side == 1), '.weight":{"dtype":"F32","shape":[', n1, ',', n2, '],"data_offsets":[', at, ',', at + 4_i8 * n1 * n2, ']}'
              head = head//trim(line); at = at + 4_i8 * n1 * n2
            else if (side == 1) then
              write (u) transpose(learned(i, L)%A)
            else
              write (u) transpose(learned(i, L)%B)
            end if
          end do
        end do
        if (pass == 1) then; write (line, '(i0)') L - 1; list = list//merge(', ', '  ', len(list) > 0)//trim(line); end if
      end do
      if (pass == 1) then
        head = head//'}'; head = head//repeat(' ', modulo(-len(head), 8))
        open (newunit=u, file=out//'/adapter_model.safetensors', access='stream', form='unformatted', status='replace')
        write (u) int(len(head), i8), head
      end if
    end do
    close (u)
    open (newunit=u, file=out//'/adapter_config.json', status='replace')
    write (u, '(a,i0,a,i0,a)') '{"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": "'//folder//'", "r": ', rank, &
      ', "lora_alpha": ', 2 * rank, ', "lora_dropout": 0.0, "bias": "none", "inference_mode": true, "layers_to_transform": ['//list//'],'
    write (u, '(a)') ' "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}'
    close (u)
    print '(2a)', 'adapters: ', out
  end subroutine
end program menard
