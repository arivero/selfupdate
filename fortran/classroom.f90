! One transformer block for the classroom: the way there, the way back, and a lesson.
!
!     gfortran classroom.f90 -o classroom && ./classroom
!
! A text of T tokens is a matrix x with one column for each token. The block turns x into y. We want y to be the matrix
! `target` (what the teacher has there) and change the block's matrices until it is. For that we need the derivative of
! the loss by every number in them. Below, dM always means: the derivative of the loss by M, an array of the shape of M.
!
! The one rule behind the way back:   if  y = matmul(W, x)  then  dW = matmul(dy, transpose(x))  and  dx = matmul(transpose(W), dy)
program classroom
  implicit none
  integer, parameter :: dp = kind(1.0d0), width = 12, units = 20, heads = 3, d = 4, T = 7
  type weights                                          ! everything that the block knows
    real(dp) :: Q(heads*d, width), K(heads*d, width), V(heads*d, width), O(width, heads*d)      ! attention
    real(dp) :: G(units, width), U(units, width), D(width, units)                                ! the MLP: gate, up, down
  end type
  type(weights) :: W, dW, probe
  real(dp) :: x(width, T), target(width, T), here, eps = 1d-6
  integer :: step

  call random_init(repeatable=.true., image_distinct=.false.)          ! the same numbers every time
  call random_number(x); x = x - 0.5d0; call random_number(target); target = target - 0.5d0
  call random(W%Q); call random(W%K); call random(W%V); call random(W%O); call random(W%G); call random(W%U); call random(W%D)

  print '(a)', 'Is the way back right? One number of each matrix, moved by a millionth:'
  here = loss(W, dW)
  probe = W; probe%Q(2, 3) = probe%Q(2, 3) + eps; call show('Q', dW%Q(2, 3))
  probe = W; probe%K(5, 1) = probe%K(5, 1) + eps; call show('K', dW%K(5, 1))
  probe = W; probe%V(9, 7) = probe%V(9, 7) + eps; call show('V', dW%V(9, 7))
  probe = W; probe%O(4, 8) = probe%O(4, 8) + eps; call show('O', dW%O(4, 8))
  probe = W; probe%G(6, 2) = probe%G(6, 2) + eps; call show('G', dW%G(6, 2))
  probe = W; probe%U(1, 9) = probe%U(1, 9) + eps; call show('U', dW%U(1, 9))
  probe = W; probe%D(3, 15) = probe%D(3, 15) + eps; call show('D', dW%D(3, 15))

  print '(/a)', 'A lesson: every step goes a little against the derivative.'
  do step = 0, 160
    here = loss(W, dW)
    if (any(step == [0, 5, 10, 20, 40, 80, 160])) print '("  step ",i4,"   loss ",f12.8)', step, here
    W%Q = W%Q - 0.05d0*dW%Q; W%K = W%K - 0.05d0*dW%K; W%V = W%V - 0.05d0*dW%V; W%O = W%O - 0.05d0*dW%O
    W%G = W%G - 0.05d0*dW%G; W%U = W%U - 0.05d0*dW%U; W%D = W%D - 0.05d0*dW%D
  end do

contains
  real(dp) function loss(W, dW)
    type(weights), intent(in) :: W
    type(weights), intent(out) :: dW
    real(dp), dimension(width, T) :: a, h, b, y, dy, dh, db
    real(dp), dimension(heads*d, T) :: q, k, v, z, dq, dk, dv, dz
    real(dp), dimension(units, T) :: g, u, m, dg, du, dm
    real(dp) :: p(T, T, heads), dp_(T, T), ds(T, T)
    integer :: n, r1, r2, j

    ! ------------------------------------------------------------ the way there
    a = normed(x)
    q = matmul(W%Q, a);  k = matmul(W%K, a);  v = matmul(W%V, a)        ! every token asks, offers, and has something to say
    do n = 1, heads
      r1 = (n - 1)*d + 1;  r2 = n*d                                     ! each head has d rows of its own
      p(:, :, n) = softmax(matmul(transpose(k(r1:r2, :)), q(r1:r2, :))/sqrt(real(d, dp)))        ! who looks at whom: (offers, asks)
      z(r1:r2, :) = matmul(v(r1:r2, :), p(:, :, n))                     ! a mixture of what the others say
    end do
    h = x + matmul(W%O, z)
    b = normed(h)
    g = matmul(W%G, b);  u = matmul(W%U, b)
    m = silu(g)*u
    y = h + matmul(W%D, m)
    loss = sum((y - target)**2)/2

    ! ------------------------------------------------------------ the way back: the same steps, the last one first
    dy = y - target
    dW%D = matmul(dy, transpose(m));  dm = matmul(transpose(W%D), dy)
    dg = dm*u*silu_slope(g);          du = dm*silu(g)
    dW%G = matmul(dg, transpose(b));  dW%U = matmul(du, transpose(b))
    db = matmul(transpose(W%G), dg) + matmul(transpose(W%U), du)
    dh = dy + normed_back(db, h)                                        ! two ways lead back to h: past the MLP, and through it
    dW%O = matmul(dh, transpose(z));  dz = matmul(transpose(W%O), dh)
    do n = heads, 1, -1
      r1 = (n - 1)*d + 1;  r2 = n*d
      dv(r1:r2, :) = matmul(dz(r1:r2, :), transpose(p(:, :, n)));  dp_ = matmul(transpose(v(r1:r2, :)), dz(r1:r2, :))
      do j = 1, T                                                       ! softmax: only differences from the mean count
        ds(:, j) = p(:, j, n)*(dp_(:, j) - dot_product(p(:, j, n), dp_(:, j)))/sqrt(real(d, dp))
      end do
      dq(r1:r2, :) = matmul(k(r1:r2, :), ds);  dk(r1:r2, :) = matmul(q(r1:r2, :), transpose(ds))
    end do
    dW%Q = matmul(dq, transpose(a));  dW%K = matmul(dk, transpose(a));  dW%V = matmul(dv, transpose(a))
  end function

  function normed(x) result(y)                          ! every column gets the size 1 (root of the mean square)
    real(dp), intent(in) :: x(:, :)
    real(dp) :: y(size(x, 1), size(x, 2))
    y = x*spread(1/sqrt(sum(x**2, 1)/size(x, 1)), 1, size(x, 1))
  end function
  function normed_back(dy, x) result(dx)                ! what points along x itself is lost
    real(dp), intent(in) :: dy(:, :), x(:, :)
    real(dp) :: dx(size(x, 1), size(x, 2)), s(size(x, 2))
    s = 1/sqrt(sum(x**2, 1)/size(x, 1))
    dx = dy*spread(s, 1, size(x, 1)) - x*spread(sum(x*dy, 1)*s**3/size(x, 1), 1, size(x, 1))
  end function
  function softmax(s) result(p)                         ! shares that add up to 1; no token sees those behind it
    real(dp), intent(in) :: s(:, :)
    real(dp) :: p(size(s, 1), size(s, 2))
    integer :: j
    p = 0
    do j = 1, size(s, 2);  p(:j, j) = exp(s(:j, j) - maxval(s(:j, j)));  p(:j, j) = p(:j, j)/sum(p(:j, j));  end do
  end function
  elemental real(dp) function silu(g)                   ! a soft switch: 0 for very negative g, g for large ones
    real(dp), intent(in) :: g
    silu = g/(1 + exp(-g))
  end function
  elemental real(dp) function silu_slope(g)
    real(dp), intent(in) :: g
    silu_slope = (1 + g*(1 - 1/(1 + exp(-g))))/(1 + exp(-g))
  end function
  subroutine random(M)
    real(dp), intent(out) :: M(:, :)
    call random_number(M);  M = (2*M - 1)/sqrt(real(size(M, 2), dp))
  end subroutine
  subroutine show(name, exact)
    character(*), intent(in) :: name
    real(dp), intent(in) :: exact
    type(weights) :: unused
    print '("  ",a,":  by formula ",f12.8,"   by trying ",f12.8)', name, exact, (loss(probe, unused) - here)/eps
  end subroutine
end program classroom
