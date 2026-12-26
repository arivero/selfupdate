! One transformer block, there and back, on the processor. block_card.cuf is the same for an NVIDIA card.
module blocks
  use basics
  use files
  implicit none
  private
  public :: block, load, there, prepare, learn, adapters, improve, give, fast          ! what the rest of the program needs
  type matrix
    real(sp), allocatable :: W(:, :)                    ! (in, out), as the file has it
    real(sp), allocatable, dimension(:, :) :: A, B      ! (rank, in) and (out, rank)
    real(sp), allocatable, dimension(:, :) :: dA, dB, mA, mB, vA, vB    ! gradients, and Adam's two averages
    real(sp), allocatable :: low(:, :)                  ! A x, for the way back
  end type
  type lesson                                           ! states that enter the block, and those that shall leave it
    real(sp), pointer, contiguous :: x(:, :) => null(), goal(:, :) => null()
    real(sp), allocatable, dimension(:, :) :: a, q, k, v                ! what never changes while the block learns: norm(x), and W' norm(x) for Q, K and V
  end type
  type square
    real(sp), allocatable :: w(:, :, :)                 ! attention weights of one text: (key, query, head)
  end type
  type block
    type(matrix) :: m(7)
    real(sp), allocatable :: norm1(:), norm2(:), normq(:), normk(:)
    real(sp) :: scale = 2
    ! what the way back needs from the way there
    real(sp), allocatable, dimension(:, :) :: a, qx, kx, qn, kn, vx, z, mid, b, g, u, mm, y
    real(sp), allocatable :: sq(:), sk(:), sb(:)
    type(square), allocatable :: p(:)
    type(lesson) :: from(2)                             ! the taught texts, and the ordinary ones
  end type

contains
  subroutine load(b, L)
    type(block), intent(inout) :: b
    integer, intent(in) :: L                            ! counted from 0, as in the file
    character(64) :: pre
    real(sp), allocatable :: x(:)
    integer :: i, in(7), out(7)
    in = [wide, wide, wide, heads * d, wide, wide, units]
    out = [heads * d, groups * d, groups * d, wide, units, units, wide]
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
    if (allocated(m%A)) call adapt(m, s, x, y)
  end subroutine
  subroutine adapt(m, s, x, y)                                          ! only the adapter's part, added to y
    type(matrix), intent(inout) :: m
    real(sp), intent(in) :: s
    real(sp), intent(in), contiguous :: x(:, :)
    real(sp), intent(inout), contiguous :: y(:, :)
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

  ! 1 / (1 + exp(-x)), exp to 2 parts in 10 million; written out so that the compiler can use its vectors
  elemental real(sp) function gate_of(x) result(y)
    real(sp), intent(in) :: x
    real(sp) :: z, n, r
    z = max(-87.0, min(87.0, -x)); n = aint(z * 1.44269504 + sign(0.5, z)); r = z - n * 0.693359375 + n * 2.12194440e-4
    y = ((((1.9875691500e-4 * r + 1.3981999507e-3) * r + 8.3334519073e-3) * r + 4.1665795894e-2) * r + 1.6666665459e-1) * r + 5.0000001201e-1
    y = 1 / (1 + (y * r * r + r + 1) * transfer(ishft(int(n) + 127, 23), 1.0))
  end function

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
    real(sp), allocatable :: s(:, :), r(:, :)           ! r: something transposed. matmul(a, transpose(b)) in one go is far slower in gfortran 15
    integer :: i, h, g, t, f, l, share
    share = heads / groups
    dk = 0; dv = 0
    !$omp parallel do collapse(2) private(s, r, h, t, f, l) schedule(dynamic)
    do i = 1, size(start)
      do g = 0, groups - 1
        f = start(i); l = f + len(i) - 1
        do h = g * share, (g + 1) * share - 1
          associate (p => b%p(i)%w(:, :, h + 1), zh => dz(h * d + 1:(h + 1) * d, f:l), kh => b%kn(g * d + 1:(g + 1) * d, f:l), &
                     qh => b%qn(h * d + 1:(h + 1) * d, f:l), vh => b%vx(g * d + 1:(g + 1) * d, f:l))
            s = matmul(transpose(vh), zh)               ! gradient of the weights, then of the scores
            r = transpose(p); dv(g * d + 1:(g + 1) * d, f:l) = dv(g * d + 1:(g + 1) * d, f:l) + matmul(zh, r)
            do t = 1, len(i)
              s(:t, t) = p(:t, t) * (s(:t, t) - dot_product(p(:t, t), s(:t, t))) / sqrt(real(d, sp))
              s(t + 1:, t) = 0
            end do
            dq(h * d + 1:(h + 1) * d, f:l) = matmul(kh, s)
            r = transpose(s); dk(g * d + 1:(g + 1) * d, f:l) = dk(g * d + 1:(g + 1) * d, f:l) + matmul(qh, r)
          end associate
        end do
      end do
    end do
  end subroutine

  ! x to y for several texts, which lie one after the other. In a training step the frozen part of Q, K and V is `known` and in its place already
  subroutine there(b, x, start, len, y, known)
    type(block), intent(inout), target :: b
    real(sp), intent(in), contiguous :: x(:, :)
    integer, intent(in) :: start(:), len(:)
    real(sp), allocatable, intent(inout) :: y(:, :)
    logical, intent(in), optional :: known
    real(sp), allocatable :: one(:)
    real(sp), pointer, contiguous :: h(:, :)
    real(sp), allocatable :: hn(:, :)
    integer :: n, r
    n = size(x, 2)
    if (present(known)) then
      call adapt(b%m(Q), b%scale, b%a, b%qx); call adapt(b%m(K), b%scale, b%a, b%kx); call adapt(b%m(V), b%scale, b%a, b%vx)
    else
      call norm(x, b%norm1, b%a, one)
      call linear(b%m(Q), b%scale, b%a, b%qx); call linear(b%m(K), b%scale, b%a, b%kx); call linear(b%m(V), b%scale, b%a, b%vx)
    end if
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
    !$omp parallel do
    do r = 1, n; b%mm(:, r) = b%g(:, r) * gate_of(b%g(:, r)) * b%u(:, r); end do                       ! silu(g) u
    call linear(b%m(DOWN), b%scale, b%mm, y)
    y = y + b%mid
  end subroutine

  ! there and back: the gradients of all adapters for the loss sum of c (mean square of y - goal)
  subroutine learn(b, part, from, start, len, c)
    type(block), intent(inout), target :: b
    integer, intent(in) :: part(:), from(:), start(:), len(:)           ! text j of the step: which states, from which column on,
    real(sp), intent(in), contiguous :: c(:)                            ! and where it goes; how much each token counts
    real(sp), allocatable :: x(:, :)
    integer :: i, r, n
    n = size(c)
    allocate (x(wide, n)); call room(b%a, wide, n); call room(b%qx, heads * d, n); call room(b%kx, groups * d, n); call room(b%vx, groups * d, n)
    !$omp parallel do private(r)
    do i = 1, size(len)
      associate (s => b%from(part(i)))
        do r = 0, len(i) - 1
          x(:, start(i) + r) = s%x(:, from(i) + r); b%a(:, start(i) + r) = s%a(:, from(i) + r)
          b%qx(:, start(i) + r) = s%q(:, from(i) + r); b%kx(:, start(i) + r) = s%k(:, from(i) + r); b%vx(:, start(i) + r) = s%v(:, from(i) + r)
        end do
      end associate
    end do
    call there(b, x, start, len, b%y, known=.true.)
    !$omp parallel do private(r)
    do i = 1, size(len)
      do r = 0, len(i) - 1
        b%y(:, start(i) + r) = 2 * c(start(i) + r) / wide * (b%y(:, start(i) + r) - b%from(part(i))%goal(:, from(i) + r))
      end do
    end do
    call back(b, b%y, start, len)
  end subroutine
  subroutine prepare(b, x, goal, px, pgoal)                             ! what the steps are taken from: here it stays where it is
    type(block), intent(inout) :: b
    real(sp), intent(in), contiguous, target :: x(:, :), goal(:, :), px(:, :), pgoal(:, :)
    real(sp), allocatable :: one(:)
    integer :: i
    b%from(1)%x => x; b%from(1)%goal => goal; b%from(2)%x => px; b%from(2)%goal => pgoal
    do i = 1, 2
      associate (s => b%from(i))
        call norm(s%x, b%norm1, s%a, one)
        call room(s%q, heads * d, size(s%x, 2)); call room(s%k, groups * d, size(s%x, 2)); call room(s%v, groups * d, size(s%x, 2))
        call mul('T', 'N', 1.0, b%m(Q)%W, s%a, 0.0, s%q); call mul('T', 'N', 1.0, b%m(K)%W, s%a, 0.0, s%k); call mul('T', 'N', 1.0, b%m(V)%W, s%a, 0.0, s%v)
      end associate
    end do
  end subroutine
  subroutine fast(how)                                                  ! only cards have a faster way
    integer, intent(in) :: how
    if (how > 0) call fail('tf32 and brief are for the versions that use a card')
  end subroutine

  ! the gradients of all adapters from dy, right after there()
  subroutine back(b, dy, start, len)
    type(block), intent(inout), target :: b
    real(sp), intent(inout), contiguous :: dy(:, :)
    integer, intent(in) :: start(:), len(:)
    real(sp), allocatable, dimension(:, :), target :: dm, dg, du, db, dz, dq, dk, dv, hd, kd
    real(sp), pointer, contiguous :: h(:, :), x(:, :)
    real(sp) :: s(units)
    integer :: n, r
    n = size(dy, 2)
    allocate (dm(units, n), db(wide, n), dz(heads * d, n), dq(heads * d, n), dk(groups * d, n), dv(groups * d, n))
    call linear_back(b%m(DOWN), b%scale, b%mm, dy, dm)
    allocate (dg, du, mold=dm)
    !$omp parallel do private(s)
    do r = 1, n
      s = gate_of(b%g(:, r))
      dg(:, r) = dm(:, r) * b%u(:, r) * s * (1 + b%g(:, r) * (1 - s)); du(:, r) = dm(:, r) * b%g(:, r) * s
    end do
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
  subroutine improve(b, rate, step)                     ! one step of Adam for all adapters
    type(block), intent(inout) :: b
    real(sp), intent(in) :: rate
    integer, intent(in) :: step
    integer :: i
    do i = 1, 7
      associate (m => b%m(i))
        call adam(m%A, m%mA, m%vA, m%dA, rate, step); call adam(m%B, m%mB, m%vB, m%dB, rate, step)
      end associate
    end do
  end subroutine
  subroutine give(b, i, A, C)                           ! the learned adapter of matrix i; the block has none afterwards
    type(block), intent(inout) :: b
    integer, intent(in) :: i
    real(sp), allocatable, intent(out) :: A(:, :), C(:, :)
    call move_alloc(b%m(i)%A, A); call move_alloc(b%m(i)%B, C)
  end subroutine
  subroutine adam(p, m, v, g, rate, step)
    real(sp), intent(inout) :: p(:, :), m(:, :), v(:, :)
    real(sp), intent(in) :: g(:, :), rate
    integer, intent(in) :: step
    real(sp) :: a, s
    a = real(rate / (1 - 0.9_dp**step), sp); s = real(1 / sqrt(1 - 0.999_dp**step), sp)
    m = 0.9 * m + 0.1 * g
    v = 0.999 * v + 0.001 * g * g
    p = p - a * m / (sqrt(v) * s + 1e-8)
  end subroutine
end module blocks
