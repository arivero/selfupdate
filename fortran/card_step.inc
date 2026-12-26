! The training step on arrays of real(SOME). block_card.cuf includes this file twice, for Fortran has no templates: with SOME = 4
! they hold 32-bit numbers, with SOME = 2 bfloat16. What makes this step faster than forward() and its mirror image is told in
! ../c/quick.h, and the order of things is that of ../c/quick.c.
  private
  public :: prepare, learn, improve
  type group                                                            ! matrices with the same input, as one: y = W' x + B t, t = scale A' x
    integer :: in = 0, out = 0, r = 0, parts = 1                        ! r: the ranks of its adapters together. All `parts` have the same rank,
    integer :: each(3) = 0                                              ! and these are their outputs
    real(SOME), device, allocatable :: A(:, :), B(:, :)                 ! (in, r) and (out, r). Zeros where a matrix has nothing to do with another one's adapter
    real(sp), device, allocatable :: dA(:, :), dB(:, :)                 ! (r, in) and (out, r)
    real(SOME), device, allocatable :: W(:, :)                          ! [W A; B' 0], (in + r, out + r). Not for Q, K and V
    real(2), device, allocatable :: H(:, :)                             ! the same in bfloat16 with A and B in two halves: see large()
  end type
  integer, parameter :: QKV = 1, OUTPUT = 2, MLP = 3, LAST = 4, of(7) = [QKV, QKV, QKV, OUTPUT, MLP, MLP, LAST]
  integer, parameter :: TILES = 6, AT_ONCE = 64                         ! the attention on the tensor cores takes texts of 32 TILES tokens, and so many of them
  integer, device, save :: spans(5, AT_ONCE)                            ! of each text: its length, the tokens before it, its place among the cells, its pack's height, and where its weights begin
  integer, parameter :: SIDE = 4, PAIRS = 4                             ! so many heads for a block of threads, and at most so many pairs for each thread
  type(group), save :: g(4)
  integer, save :: first(7), rank(7)                                    ! where each matrix sits in its group: behind these outputs and adapters
  integer, save :: rows = 0, cells = 0, squares = 0                     ! the room that there is
  logical, save :: halves
  real(sp), device, allocatable, save :: x(:, :), goal(:, :)            ! all states that steps are taken from
  real(SOME), device, allocatable, save :: known(:, :)                  ! for each of them norm(x), and the products of Q, K and V with it
  real(SOME), device, allocatable, dimension(:, :), save :: a, more, s3, z, o, b, gu, mm, qp, kp, vp, zp  ! more: what the adapters of Q, K and V give
  real(SOME), device, allocatable, dimension(:), save :: p, dw, dS
  real(sp), device, allocatable, save :: mid(:, :), lack(:, :), s(:), c(:), S4(:)
  real(2), device, allocatable, save :: hi(:), lo(:)
  integer, device, allocatable, dimension(:), save :: src, base, high, place, lens      ! of each token: its state, and its seat in the attention; of each text: its length

contains
  ! ---- the loops
  ! Into the attention and out of it: each head of a token has 32 threads, a group that can add up without shared memory. A thread takes some pairs of numbers,
  ! one from each half of the head's m, for these are the pairs that a rotation mixes. All of them stay in its registers from the first loop to the last.
  attributes(global) subroutine enter_crew(to, known, more, skip, w, normed, turned, src, base, high, place, all, many, m, l, wide, e)
    integer, value :: skip, normed, turned, all, many, m, l, wide       ! one head's m numbers of one token: what is known from place `skip` on, and what the
    real(sp), value :: e                                                ! adapters give, are added, normed, turned and brought to their place
    real(SOME), device :: to(m, *), known(l, *), more(l - wide, *)
    real(sp), device :: w(*)
    integer, device :: src(*), base(*), high(*), place(*)
    real(sp) :: u(PAIRS), t(PAIRS), q, c, s, y, z
    integer :: r, h, i, j, cell, half, at, col, pos
    cell = (blockidx%x - 1) * SIDE + threadidx%y - 1
    if (cell >= all) return
    r = cell / many + 1; h = cell - (r - 1) * many; half = m / 2; at = skip + h * m; pos = src(r); q = 0
    do i = 1, PAIRS
      if (32 * i <= half) then
        j = threadidx%x + 32 * (i - 1)
        u(i) = get(known(wide + at + j, pos)) + get(more(at + j, r)); t(i) = get(known(wide + at + j + half, pos)) + get(more(at + j + half, r))
        q = q + u(i) * u(i) + t(i) * t(i)
      end if
    end do
    if (normed == 1) then; q = 1 / sqrt(sum_up(q) / m + e); else; q = 1; end if
    col = base(r) * many + h * high(r) + place(r) + 1; pos = place(r)
    do i = 1, PAIRS
      if (32 * i <= half) then
        j = threadidx%x + 32 * (i - 1); y = u(i) * q; z = t(i) * q
        if (normed == 1) then; y = y * w(j); z = z * w(j + half); end if
        if (turned == 1) then
          c = cs(j, pos); s = sn(j, pos); call put(to(j, col), y * c - z * s); call put(to(j + half, col), z * c + y * s)
        else
          call put(to(j, col), y); call put(to(j + half, col), z)
        end if
      end if
    end do
  end subroutine
  attributes(global) subroutine enter_back_crew(dq, from, known, more, skip, w, normed, turned, src, base, high, place, all, many, m, l, wide, e)
    integer, value :: skip, normed, turned, all, many, m, l, wide       ! and the gradient back to the columns of dq
    real(sp), value :: e
    real(SOME), device :: dq(l - wide, *), from(m, *), known(l, *), more(l - wide, *)
    real(sp), device :: w(*)
    integer, device :: src(*), base(*), high(*), place(*)
    real(sp) :: u(PAIRS), t(PAIRS), y(PAIRS), z(PAIRS), q, f, c, s, v
    integer :: r, h, i, j, cell, half, at, col, pos, state
    cell = (blockidx%x - 1) * SIDE + threadidx%y - 1
    if (cell >= all) return
    r = cell / many + 1; h = cell - (r - 1) * many; half = m / 2; at = skip + h * m; state = src(r); pos = place(r); col = base(r) * many + h * high(r) + pos + 1
    q = 0; f = 0
    do i = 1, PAIRS                                                     ! the gradient, turned back; and what the norm's gradient needs
      if (32 * i <= half) then
        j = threadidx%x + 32 * (i - 1); y(i) = get(from(j, col)); z(i) = get(from(j + half, col))
        if (turned == 1) then
          c = cs(j, pos); s = sn(j, pos); v = y(i); y(i) = v * c + z(i) * s; z(i) = z(i) * c - v * s
        end if
        if (normed == 1) then
          y(i) = y(i) * w(j); z(i) = z(i) * w(j + half)
          u(i) = get(known(wide + at + j, state)) + get(more(at + j, r)); t(i) = get(known(wide + at + j + half, state)) + get(more(at + j + half, r))
          q = q + u(i) * u(i) + t(i) * t(i); f = f + y(i) * u(i) + z(i) * t(i)
        end if
      end if
    end do
    if (normed == 1) then; q = 1 / sqrt(sum_up(q) / m + e); f = sum_up(f) * q * q * q / m; end if
    do i = 1, PAIRS
      if (32 * i <= half) then
        j = threadidx%x + 32 * (i - 1)
        if (normed == 1) then; y(i) = y(i) * q - u(i) * f; z(i) = z(i) * q - t(i) * f; end if
        call put(dq(at + j, r), y(i)); call put(dq(at + j + half, r), z(i))
      end if
    end do
  end subroutine
  ! ---- the attention in bfloat16 on the card's tensor cores, as in ../c/attend_cuda.cu, whose first lines tell the idea: only the triangle of scores that is needed, and
  ! nothing leaves the registers before weights and sums are done. nvfortran has the tensor cores for TF32, in which every bfloat16 number is exact.
  ! 32 threads multiply 16 x 8 numbers by 8 x 16. Thread 4 u + l (l < 4) holds, counted from 0,
  !   a%x(i + 1): row u + 8 mod(i, 2), column l + 4 (i / 2)            four numbers of the first factor
  !   b%x(i + 1): row l + 4 mod(i, 2), column u + 8 (i / 2)            four of the second
  !   c%x(i + 1): row u + 8 mod(i / 2, 2), column 2 l + 8 (i / 4) + mod(i, 2)                  and eight of the sum
  !
  ! A block takes 32 tokens of one head. There, x = Q, y = K, v = V and out = Z; on the way back x = dZ, y = V, v = K and out = dQ
  attributes(global) subroutine rows_crew(x, lx, y, v, out, lo, p, e, spans, heads, groups, m, scale, back)
    integer, value :: lx, lo, heads, groups, m, back
    real(sp), value :: scale
    integer, device :: spans(5, *)
    real(SOME), device :: x(0:*), y(0:*), v(0:*), out(0:*), p(0:*), e(0:*)
    real(SOME), shared :: board(0:32 * TILES + 7, 0:31)                 ! P or E of these tokens, for the second product
    real(sp), shared :: pool(0:31, 0:1, 2)
    type(factor_a) :: a
    type(factor_b) :: b
    type(sums) :: tile(0:TILES - 1), total(0:3)
    integer :: text, h, g, n, high, x0, y0, o0, p0, base, first, side, lower, u, l, i, j, t, r, k, f
    real(sp) :: top(0:1), all(0:1), w, s
    real(SOME) :: short
    text = blockidx%z; n = spans(1, text); base = 32 * (blockidx%x - 1)
    if (base >= n) return
    h = blockidx%y - 1; g = h / (heads / groups); high = spans(4, text)
    x0 = (spans(3, text) * heads + h * high) * m; y0 = (spans(3, text) * groups + g * high) * m; p0 = spans(5, text) + h * high * high; o0 = x0
    if (back == 1) then; x0 = spans(2, text) * lx + h * m; else; o0 = spans(2, text) * lo + h * m; end if
    ! four groups of threads: 16 tokens for each two of them. In the first product each takes half of the keys, in the second half of the m numbers
    j = threadidx%x - 1; u = iand(j / 4, 7); l = iand(j, 3); side = iand(j / 32, 1); lower = 16 * (j / 64); first = base + lower
    do t = 0, TILES - 1; tile(t)%x = 0.0; end do
    do j = 0, m - 1, 8                                                  ! Q K' or dZ V'
      do i = 0, 3
        r = first + u + 8 * mod(i, 2); f = j + l + 4 * (i / 2); w = 0
        if (r < n) w = get(x(x0 + r * lx + f))
        a%x(i + 1) = w
      end do
      !dir$ unroll
      do t = 0, TILES - 1
        if (t < blockidx%x) then
          do i = 0, 3
            k = 32 * t + 16 * side + u + 8 * (i / 2); f = j + l + 4 * mod(i, 2); w = 0
            if (k < n) w = get(y(y0 + k * m + f))
            b%x(i + 1) = w
          end do
          call wmmaMatMul(tile(t), a, b, tile(t))
        end if
      end do
    end do

    top = -huge(1.0_sp); all = 0                                        ! the highest score of each row, or its share of the mean of dZ V' under P
    !dir$ unroll
    do t = 0, TILES - 1
      if (t >= blockidx%x) cycle
      do j = 0, 7
        i = mod(j / 2, 2); r = first + u + 8 * i; k = 32 * t + 16 * side + 2 * l + 8 * (j / 4) + mod(j, 2); w = tile(t)%x(j + 1)
        if (back == 1) then
          short = 0.0
          if (r < n .and. k <= r) then; short = p(p0 + r * high + k); w = rounded(w); else; w = 0; end if
          board(k, r - base) = short; all(i) = all(i) + w * get(short)
        else
          w = merge(scale * w, -huge(1.0_sp), r < n .and. k <= r); top(i) = max(top(i), w)
        end if
        tile(t)%x(j + 1) = w
      end do
    end do
    if (back == 0) then                                                 ! a row lies in four threads of each of two groups
      do i = 0, 1
        w = top(i); w = max(w, __shfl_xor(w, 1)); w = max(w, __shfl_xor(w, 2))
        if (l == 0) pool(lower + u + 8 * i, side, 1) = w
      end do
      call syncthreads()
      do i = 0, 1
        r = lower + u + 8 * i; top(i) = max(pool(r, 0, 1), pool(r, 1, 1))
        if (base + r >= n) top(i) = 0
      end do
      !dir$ unroll
      do t = 0, TILES - 1
        if (t >= blockidx%x) cycle
        do j = 0, 7; i = mod(j / 2, 2); w = exp(tile(t)%x(j + 1) - top(i)); tile(t)%x(j + 1) = w; all(i) = all(i) + w; end do
      end do
    end if
    do i = 0, 1
      w = all(i); w = w + __shfl_xor(w, 1); w = w + __shfl_xor(w, 2)
      if (l == 0) pool(lower + u + 8 * i, side, 2) = w
    end do
    call syncthreads()
    do i = 0, 1
      r = lower + u + 8 * i; all(i) = pool(r, 0, 2) + pool(r, 1, 2)
      if (back == 0 .and. all(i) > 0) all(i) = 1 / all(i)
    end do
    !dir$ unroll
    do t = 0, TILES - 1                                                 ! P, or E = P (dZ V' - mean). Rounded once, so that both products see the same numbers
      if (t >= blockidx%x) cycle
      do j = 0, 7
        i = mod(j / 2, 2); r = first + u + 8 * i; k = 32 * t + 16 * side + 2 * l + 8 * (j / 4) + mod(j, 2); w = tile(t)%x(j + 1)
        if (back == 1) then; w = get(board(k, r - base)) * (w - all(i)); else; w = w * all(i); end if
        call put(short, w); board(k, r - base) = short
        if (r < n .and. k < n) then
          if (back == 1) then; e(p0 + r * high + k) = short; else; p(p0 + r * high + k) = short; end if
        end if
      end do
    end do
    call syncthreads()

    do t = 0, 3; total(t)%x = 0.0; end do
    do j = 0, base + 31, 8                                              ! P V or E K
      do i = 0, 3; r = lower + u + 8 * mod(i, 2); k = j + l + 4 * (i / 2); a%x(i + 1) = get(board(k, r)); end do
      !dir$ unroll
      do t = 0, 3
        if (t >= m / 32) cycle
        do i = 0, 3
          k = j + l + 4 * mod(i, 2); f = side * (m / 2) + 16 * t + u + 8 * (i / 2); w = 0
          if (k < n) w = get(v(y0 + k * m + f))
          b%x(i + 1) = w
        end do
        call wmmaMatMul(total(t), a, b, total(t))
      end do
    end do
    s = merge(scale, 1.0_sp, back == 1)
    !dir$ unroll
    do t = 0, 3
      if (t >= m / 32) cycle
      do j = 0, 7
        r = first + u + 8 * mod(j / 2, 2); f = side * (m / 2) + 16 * t + 2 * l + 8 * (j / 4) + mod(j, 2)
        if (r < n) call put(out(o0 + r * lo + f), s * total(t)%x(j + 1))
      end do
    end do
  end subroutine
  ! 32 keys of one group: dK = scale E' Q, or dV = P' dZ if `values` is 1. All heads that share them are added up before anything is rounded
  attributes(global) subroutine keys_crew(weights, x, lx, out, spans, heads, groups, m, scale, values)
    integer, value :: lx, heads, groups, m, values
    real(sp), value :: scale
    integer, device :: spans(5, *)
    real(SOME), device :: weights(0:*), x(0:*), out(0:*)
    type(factor_a) :: a
    type(factor_b) :: b
    type(sums) :: total(0:3)
    integer :: text, g, h, n, high, x0, p0, o0, base, first, side, u, l, i, j, t, r, k, f
    real(sp) :: w
    text = blockidx%z; n = spans(1, text); base = 32 * (blockidx%x - 1)
    if (base >= n) return
    g = blockidx%y - 1; high = spans(4, text); o0 = (spans(3, text) * groups + g * high) * m
    j = threadidx%x - 1; u = iand(j / 4, 7); l = iand(j, 3); first = base + 16 * (j / 64); side = iand(j / 32, 1) * (m / 2)
    do t = 0, 3; total(t)%x = 0.0; end do
    do h = g * (heads / groups), (g + 1) * (heads / groups) - 1
      p0 = spans(5, text) + h * high * high; x0 = (spans(3, text) * heads + h * high) * m
      if (values == 1) x0 = spans(2, text) * lx + h * m
      do j = base, n - 1, 8
        do i = 0, 3                                                     ! the weights, transposed
          k = first + u + 8 * mod(i, 2); r = j + l + 4 * (i / 2); w = 0
          if (r < n .and. k <= r) w = get(weights(p0 + r * high + k))
          a%x(i + 1) = w
        end do
        !dir$ unroll
        do t = 0, 3
          if (t >= m / 32) cycle
          do i = 0, 3
            r = j + l + 4 * mod(i, 2); f = side + 16 * t + u + 8 * (i / 2); w = 0
            if (r < n) w = get(x(x0 + r * lx + f))
            b%x(i + 1) = w
          end do
          call wmmaMatMul(total(t), a, b, total(t))
        end do
      end do
    end do
    !dir$ unroll
    do t = 0, 3
      if (t >= m / 32) cycle
      do j = 0, 7
        k = first + u + 8 * mod(j / 2, 2); f = side + 16 * t + 2 * l + 8 * (j / 4) + mod(j, 2)
        if (k < n) call put(out(o0 + k * m + f), scale * total(t)%x(j + 1))
      end do
    end do
  end subroutine
  attributes(global) subroutine choose_crew(p, S, T, many, lens)        ! scores to weights: every token sees itself and what stands before it
    integer, value :: T, many
    real(SOME), device :: p(T, *)
    real(sp), device :: S(T, *)
    integer, device :: lens(*)
    real(sp), shared :: pool(CREW / 32), pool2(CREW / 32)
    real(sp) :: top, all
    integer :: c, j, k, me, seen
    c = blockidx%x; me = threadidx%x; j = mod(c - 1, T) + 1; seen = merge(j, 0, j <= lens((c - 1) / (T * many) + 1)); top = -huge(top); all = 0
    do k = me, seen, CREW; top = max(top, S(k, c)); end do
    k = 1
    do while (k < 32); top = max(top, __shfl_xor(top, k)); k = 2 * k; end do
    if (mod(me, 32) == 1) pool(me / 32 + 1) = top
    call syncthreads()
    top = max(pool(1), pool(2), pool(3), pool(4))
    do k = me, seen, CREW; all = all + exp(S(k, c) - top); end do
    all = sum_up(all)
    if (mod(me, 32) == 1) pool2(me / 32 + 1) = all
    call syncthreads()
    all = 1 / (pool2(1) + pool2(2) + pool2(3) + pool2(4))
    do k = me, T, CREW
      if (k <= seen) then; call put(p(k, c), exp(S(k, c) - top) * all); else; call put(p(k, c), 0.0); end if
    end do
  end subroutine
  attributes(global) subroutine choose_back_crew(dp, dS, p, T, many, lens)
    integer, value :: T, many
    real(SOME), device :: dp(T, *), dS(T, *), p(T, *)
    integer, device :: lens(*)
    real(sp), shared :: pool(CREW / 32)
    real(sp) :: mean
    integer :: c, j, k, me, seen
    c = blockidx%x; me = threadidx%x; j = mod(c - 1, T) + 1; seen = merge(j, 0, j <= lens((c - 1) / (T * many) + 1)); mean = 0
    do k = me, seen, CREW; mean = mean + get(p(k, c)) * get(dS(k, c)); end do
    mean = sum_up(mean)
    if (mod(me, 32) == 1) pool(me / 32 + 1) = mean
    call syncthreads()
    mean = pool(1) + pool(2) + pool(3) + pool(4)
    do k = me, T, CREW
      if (k <= seen) then; call put(dp(k, c), get(p(k, c)) * (get(dS(k, c)) - mean)); else; call put(dp(k, c), 0.0); end if
    end do
  end subroutine
  attributes(global) subroutine carry_crew(z, l, zp, back, base, high, place, many, m)          ! from the attention's matrices to one column for each token, or back
    integer, value :: l, back, many, m
    real(SOME), device :: z(l, *), zp(m, *)
    integer, device :: base(*), high(*), place(*)
    integer :: r, j, h, col
    r = blockidx%x
    do j = threadidx%x, many * m, CREW
      h = (j - 1) / m; col = base(r) * many + h * high(r) + place(r) + 1
      if (back == 1) then; zp(j - h * m, col) = z(j, r); else; z(j, r) = zp(j - h * m, col); end if
    end do
  end subroutine
  attributes(global) subroutine middle_crew(mid, b, lack, s, o, x, goal, src, w, m, lb, lo, e)  ! mid = x + o, b = norm(mid), lack = mid - goal
    integer, value :: m, lb, lo
    real(sp), value :: e
    real(sp), device :: mid(m, *), lack(m, *), s(*), x(m, *), goal(m, *), w(*)
    real(SOME), device :: b(lb, *), o(lo, *)
    integer, device :: src(*)
    real(sp), shared :: pool(CREW / 32)
    real(sp) :: q, v
    integer :: r, j, me, from
    r = blockidx%x; me = threadidx%x; from = src(r); q = 0
    do j = me, m, CREW; v = x(j, from) + get(o(j, r)); mid(j, r) = v; lack(j, r) = v - goal(j, from); q = q + v * v; end do
    q = sum_up(q)
    if (mod(me, 32) == 1) pool(me / 32 + 1) = q
    call syncthreads()
    q = 1 / sqrt((pool(1) + pool(2) + pool(3) + pool(4)) / m + e)
    if (me == 1) s(r) = q
    do j = me, m, CREW; call put(b(j, r), w(j) * (x(j, from) + get(o(j, r))) * q); end do
  end subroutine
  attributes(global) subroutine middle_back_crew(dmid, db, mid, lack, s, c, w, m, lo, lb)
    integer, value :: m, lo, lb
    real(SOME), device :: dmid(lo, *), db(lb, *)
    real(sp), device :: mid(m, *), lack(m, *), s(*), c(*), w(*)
    real(sp), shared :: pool(CREW / 32)
    real(sp) :: q, k, e
    integer :: r, j, me
    r = blockidx%x; me = threadidx%x; q = 0; k = 2 * c(r) / m; e = s(r)
    do j = me, m, CREW; q = q + w(j) * get(db(j, r)) * mid(j, r); end do
    q = sum_up(q)
    if (mod(me, 32) == 1) pool(me / 32 + 1) = q
    call syncthreads()
    q = (pool(1) + pool(2) + pool(3) + pool(4)) * e**3 / m
    do j = me, m, CREW; call put(dmid(j, r), k * lack(j, r) + w(j) * get(db(j, r)) * e - mid(j, r) * q); end do
  end subroutine
  attributes(global) subroutine gather_crew(a, known, src, m, la, l)
    integer, value :: m, la, l
    real(SOME), device :: a(la, *), known(l, *)
    integer, device :: src(*)
    integer :: j
    do j = threadidx%x, m, CREW; a(j, blockidx%x) = known(j, src(blockidx%x)); end do
  end subroutine
  attributes(global) subroutine silu_crew(m, gu, units, lm, l)
    integer, value :: units, lm, l
    real(SOME), device :: m(lm, *), gu(l, *)
    real(sp) :: v
    integer :: j, r
    r = blockidx%x
    do j = threadidx%x, units, blockdim%x; v = get(gu(j, r)); call put(m(j, r), v / (1 + exp(-v)) * get(gu(units + j, r))); end do
  end subroutine
  attributes(global) subroutine silu_back_crew(gu, dm, units, l, lm)    ! g and u become their own gradients
    integer, value :: units, l, lm
    real(SOME), device :: gu(l, *), dm(lm, *)
    real(sp) :: v, u, s, y
    integer :: j, r
    r = blockidx%x
    do j = threadidx%x, units, blockdim%x
      v = get(gu(j, r)); u = get(gu(units + j, r)); y = get(dm(j, r)); s = 1 / (1 + exp(-v))
      call put(gu(j, r), y * u * s * (1 + v * (1 - s))); call put(gu(units + j, r), y * v * s)
    end do
  end subroutine
  attributes(global) subroutine miss_crew(dy, lack, c, m, l)
    integer, value :: m, l
    real(SOME), device :: dy(l, *)
    real(sp), device :: lack(m, *), c(*)
    real(sp) :: k
    integer :: j, r
    r = blockidx%x; k = 2 * c(r) / m
    do j = threadidx%x, m, CREW; call put(dy(j, r), k * lack(j, r)); end do
  end subroutine
  attributes(global) subroutine halves_crew(hi, lo, l, x, lx, in, more)         ! x = hi + lo. The last `more` numbers are written twice, for each half of the adapters
    integer, value :: l, lx, in, more
    real(2), device :: hi(l, *), lo(l, *)
    real(SOME), device :: x(lx, *)
    real(sp) :: v, h
    integer :: j, r
    r = blockidx%x
    do j = threadidx%x, in + more, blockdim%x
      v = get(x(j, r)); h = rounded(v); call put(hi(j, r), h); call put(lo(j, r), v - h)
      if (j > in) then; call put(hi(j + more, r), h); call put(lo(j + more, r), v - h); end if
    end do
  end subroutine
  attributes(global) subroutine bring_crew(to, lt, from, m)             ! columns of m 32-bit numbers to columns that are lt numbers long
    integer, value :: lt, m
    real(SOME), device :: to(lt, *)
    real(sp), device :: from(m, *)
    integer :: j
    do j = threadidx%x, m, blockdim%x; call put(to(j, blockidx%x), from(j, blockidx%x)); end do
  end subroutine
  attributes(global) subroutine bring_brief_crew(to, lt, from, m)
    integer, value :: lt, m
    real(2), device :: to(lt, *)
    real(sp), device :: from(m, *)
    integer :: j
    do j = threadidx%x, m, blockdim%x; call put(to(j, blockidx%x), from(j, blockidx%x)); end do
  end subroutine
  ! One step of Adam for A (turned = 1) or B, p(n1, n2), whose gradient begins at d(f1 + 1, f2 + 1). Copies go to thin, and of what kind `big` says (0: none, 1, or
  ! 2: by halves) to W or H, where the adapters begin behind `behind` rows or columns. (Such loops as !$cuf kernel do would be shorter, but nvfortran 26.11
  ! mixes up the two copies of this file then.)
  attributes(global) subroutine adam_crew(p, m, v, d, ld, f1, f2, n1, n2, turned, thin, lt, W, H, lw, lh, behind, second, big, a, s)
    integer, value :: ld, f1, f2, n1, n2, turned, lt, lw, lh, behind, second, big
    real(sp), device :: p(n1, *), m(n1, *), v(n1, *), d(ld, *)
    real(SOME), device :: thin(lt, *), W(lw, *)
    real(2), device :: H(lh, *)
    real(sp), value :: a, s
    real(sp) :: q, g
    integer :: i, j, k, x, y
    k = (blockidx%x - 1) * blockdim%x + threadidx%x - 1
    if (k >= n1 * n2) return
    j = k / n1 + 1; i = k - (j - 1) * n1 + 1; x = f1 + i; y = f2 + j
    g = d(x, y); m(i, j) = 0.9 * m(i, j) + 0.1 * g; v(i, j) = 0.999 * v(i, j) + 0.001 * g * g
    q = p(i, j) - a * m(i, j) / (sqrt(v(i, j)) * s + 1e-8); p(i, j) = q
    if (turned == 1) then                                               ! A: number i of the adapter for input j
      call put(thin(y, x), q)
      if (big == 1) call put(W(y, behind + x), q)
      if (big == 2) then; g = rounded(q); call put(H(y, behind + x), g); call put(H(y, behind + second + x), q - g); end if
    else                                                                ! B: output i of the adapter's number j
      call put(thin(x, y), q)
      if (big == 1) call put(W(behind + y, x), q)
      if (big == 2) then; g = rounded(q); call put(H(behind + y, x), g); call put(H(behind + second + y, x), q - g); end if
    end if
  end subroutine
  subroutine improve(w, rate, n)                                        ! the adapters learn
    type(matrix), intent(inout) :: w(7)
    real(sp), intent(in) :: rate
    integer, intent(in) :: n
    real(sp) :: a, s
    integer :: i, k, r, big
    a = real(rate / (1 - 0.9_dp**n), sp); s = real(1 / sqrt(1 - 0.999_dp**n), sp)
    do i = 1, 7
      k = of(i); r = size(w(i)%A, 1); big = merge(0, merge(2, 1, halves), k == QKV)
      associate (A_ => w(i)%A, B_ => w(i)%B)
        call adam_crew<<<(size(A_) + 255) / 256, 256, 0, queue>>>(A_, w(i)%mA, w(i)%vA, g(k)%dA, g(k)%r, rank(i), 0, r, size(A_, 2), 1, g(k)%A, g(k)%in, g(k)%W, g(k)%H, &
                                                                  size(g(k)%W, 1), size(g(k)%H, 1), g(k)%out, g(k)%r, big, a, s)
        call adam_crew<<<(size(B_) + 255) / 256, 256, 0, queue>>>(B_, w(i)%mB, w(i)%vB, g(k)%dB, g(k)%out, first(i), rank(i), size(B_, 1), r, 0, g(k)%B, g(k)%out, g(k)%W, g(k)%H, &
                                                                  size(g(k)%W, 1), size(g(k)%H, 1), g(k)%in, g(k)%r, big, a, s)
      end associate
    end do
  end subroutine

  ! ---- products
  subroutine large(k, back, n, x, lx, beta, y, ly, full)                ! y = [W; B']' [x; t] + beta y; or back, y = [W A] [dy; s]
    ! In 32 bits by halves: published weights are in bfloat16 already, so x = hi + lo in two brief products gives the same and is faster. A and B come in
    ! two halves as well; lo does not need the small ones
    integer, intent(in) :: k, n, lx, ly
    logical, intent(in) :: back
    real(SOME), device :: x(lx, *)
    real(sp), intent(in) :: beta
    type(c_devptr), intent(in) :: y
    logical, intent(in) :: full
    integer :: from, to, wide2
    character :: turn
    from = merge(g(k)%out, g(k)%in, back); to = merge(g(k)%in, g(k)%out, back); turn = merge('N', 'T', back)
    if (.not. halves) then
      call product(turn, 'N', to, n, from + g(k)%r, 1.0, c_devloc(g(k)%W), size(g(k)%W, 1), c_devloc(x), lx, beta, y, ly, full); return
    end if
    wide2 = from + 2 * g(k)%r
    call halves_crew<<<n, 2 * CREW, 0, queue>>>(hi, lo, wide2, x, lx, from, g(k)%r)
    call product_brief(turn, 'N', to, n, wide2, 1.0, c_devloc(g(k)%H), size(g(k)%H, 1), c_devloc(hi), wide2, beta, y, ly)
    call product_brief(turn, 'N', to, n, wide2 - g(k)%r, 1.0, c_devloc(g(k)%H), size(g(k)%H, 1), c_devloc(lo), wide2, 1.0, y, ly)
  end subroutine
  subroutine behind(k, n, scale, x, lx)                                 ! what the adapters make of x goes behind it: t = scale A' x
    integer, intent(in) :: k, n, lx
    real(sp), intent(in) :: scale
    real(SOME), device :: x(lx, *)
    call product('T', 'N', g(k)%r, n, g(k)%in, scale, c_devloc(g(k)%A), g(k)%in, c_devloc(x), lx, 0.0, c_devloc(x(g(k)%in + 1, 1)), lx, .false.)
  end subroutine
  subroutine learned(k, n, scale, x, lx, dy, ly, s, ls)                 ! dA and dB; s = scale B' dy
    integer, intent(in) :: k, n, lx, ly, ls
    real(sp), intent(in) :: scale
    real(SOME), device :: x(lx, *), dy(ly, *)
    real(SOME), device :: s(ls, *)
    integer :: i, at, from, r
    r = g(k)%r / g(k)%parts; at = 0
    do i = 1, g(k)%parts                                                ! the parts of B that are not zero
      from = (i - 1) * r + 1
      call product('N', 'T', g(k)%each(i), r, n, 1.0, c_devloc(dy(at + 1, 1)), ly, c_devloc(x(g(k)%in + from, 1)), lx, 0.0, c_devloc(g(k)%dB(at + 1, from)), g(k)%out, .true.)
      call product('T', 'N', r, n, g(k)%each(i), scale, c_devloc(g(k)%B(at + 1, from)), g(k)%out, c_devloc(dy(at + 1, 1)), ly, 0.0, c_devloc(s(from, 1)), ls, .false.)
      at = at + g(k)%each(i)
    end do
    call product('N', 'T', g(k)%r, g(k)%in, n, 1.0, c_devloc(s), ls, c_devloc(x), lx, 0.0, c_devloc(g(k)%dA), g(k)%r, .true.)
  end subroutine

  ! ---- before the steps of a block: its matrices, and all states that they are taken from
  subroutine prepare(w, norm1, x1, goal1, x2, goal2)
    type(matrix), intent(inout) :: w(7)
    real(sp), device :: norm1(:)
    real(sp), intent(in), contiguous :: x1(:, :), goal1(:, :), x2(:, :), goal2(:, :)
    real(SOME), device, allocatable :: W3(:, :)
    real(sp), device, allocatable :: a(:, :), one(:)
    integer, parameter :: ATONCE = 8192
    integer :: i, j, k, r, m, n, n1, n2
    logical :: before
    if (mod(d, 64) /= 0 .or. d > 64 * PAIRS) call fail('the loops of this step are made for heads of 64, 128 or 256 numbers')
    r = size(w(1)%A, 1); m = groups * d; n1 = size(x1, 2); n2 = size(x2, 2)
    first = [0, heads * d, heads * d + m, 0, 0, units, 0]; rank = [0, r, 2 * r, 0, 0, r, 0]
    before = halves; halves = way == 0
    do i = 4, 7; if (halves) halves = is_brief(w(i)%W, size(w(i)%W)); end do
    if (rows > 0 .and. (halves .neqv. before .or. g(1)%r /= 3 * r)) call drop_room()
    if (g(1)%r /= 3 * r .or. (halves .neqv. before)) then
      g%in = [wide, heads * d, wide, units]; g%out = [heads * d + 2 * m, wide, 2 * units, wide]; g%r = [3 * r, r, 2 * r, r]
      g%parts = [3, 1, 2, 1]; g(QKV)%each = [heads * d, m, m]; g(OUTPUT)%each(1) = wide; g(MLP)%each(1:2) = units; g(LAST)%each(1) = wide
      do k = 1, 4
        if (allocated(g(k)%A)) deallocate (g(k)%A, g(k)%B, g(k)%dA, g(k)%dB, g(k)%W, g(k)%H)
        allocate (g(k)%A(g(k)%in, g(k)%r), g(k)%B(g(k)%out, g(k)%r), g(k)%dA(g(k)%r, g(k)%in), g(k)%dB(g(k)%out, g(k)%r))
        i = merge(0, 1, k == QKV .or. halves); j = merge(1, 0, k /= QKV .and. halves)          ! arrays that nobody needs get one number
        allocate (g(k)%W(max(1, i * (g(k)%in + g(k)%r)), max(1, i * (g(k)%out + g(k)%r))), g(k)%H(max(1, j * (g(k)%in + 2 * g(k)%r)), max(1, j * (g(k)%out + 2 * g(k)%r))))
      end do
    end if
    allocate (W3(wide, g(QKV)%out))
    do k = 1, 4
      call clear(c_devloc(g(k)%A), SOME * size(g(k)%A)); call clear(c_devloc(g(k)%B), SOME * size(g(k)%B)); call clear(c_devloc(g(k)%dA), 4 * size(g(k)%dA))
      call clear(c_devloc(g(k)%dB), 4 * size(g(k)%dB)); call clear(c_devloc(g(k)%W), SOME * size(g(k)%W)); call clear(c_devloc(g(k)%H), 2 * size(g(k)%H))
    end do
    do i = 1, 7
      k = of(i)
      if (k == QKV) then; call bring_crew<<<size(w(i)%W, 2), 2 * CREW, 0, queue>>>(W3(1, first(i) + 1), wide, w(i)%W, wide)
      else if (halves) then; call bring_brief_crew<<<size(w(i)%W, 2), 2 * CREW, 0, queue>>>(g(k)%H(1, first(i) + 1), size(g(k)%H, 1), w(i)%W, size(w(i)%W, 1))
      else; call bring_crew<<<size(w(i)%W, 2), 2 * CREW, 0, queue>>>(g(k)%W(1, first(i) + 1), size(g(k)%W, 1), w(i)%W, size(w(i)%W, 1)); end if
    end do
    call improve(w, 0.0, 1)                                             ! with gradients that are zero: only the copies of A and B
    if (allocated(x)) then; if (size(x, 2) /= n1 + n2) deallocate (x, goal, known); end if
    if (.not. allocated(x)) allocate (x(wide, n1 + n2), goal(wide, n1 + n2), known(wide + g(QKV)%out, n1 + n2))
    call send(x, x1, wide * n1); call send(goal, goal1, wide * n1)
    if (n2 > 0) then; call send(x(1, n1 + 1), x2, wide * n2); call send(goal(1, n1 + 1), goal2, wide * n2); end if
    allocate (a(wide, ATONCE), one(ATONCE))
    do j = 0, n1 + n2 - 1, ATONCE
      n = min(ATONCE, n1 + n2 - j)
      call norm_k(x(1, j + 1), norm1, a, one, wide, n); call bring_crew<<<n, 2 * CREW, 0, queue>>>(known(1, j + 1), size(known, 1), a, wide)
      call product('T', 'N', g(QKV)%out, n, wide, 1.0, c_devloc(W3), wide, c_devloc(known(1, j + 1)), size(known, 1), 0.0, c_devloc(known(wide + 1, j + 1)), size(known, 1), .false.)
    end do
    call check(cudaStreamSynchronize(queue))
    deallocate (a, one, W3)
  end subroutine
  subroutine drop_room()                                                ! what depends on the rank and on the way of the products
    deallocate (a, more, s3, z, o, b, gu, mm, mid, lack, s, c, hi, lo, src, base, high, place, lens); rows = 0
  end subroutine
  subroutine make_room(n, more_cells, more_squares, r)                  ! for so many tokens, columns of the attention, and weights
    integer, intent(in) :: n, more_cells, more_squares, r
    integer :: m
    if (n > rows .or. more_cells > cells .or. more_squares > squares) call check(cudaStreamSynchronize(queue))
    if (n > rows) then
      if (rows > 0) call drop_room()
      rows = n + n / 8; m = merge(rows * (2 * units + 4 * r), 1, halves)
      allocate (a(wide + 3 * r, rows), more(g(QKV)%out, rows), s3(3 * r, rows), z(heads * d + r, rows), o(wide + r, rows), b(wide + 2 * r, rows), mm(units + r, rows))
      allocate (gu(max(2 * units + 2 * r, g(QKV)%out), rows))           ! later it has room for dq, dk and dv
      allocate (mid(wide, rows), lack(wide, rows), s(rows), c(rows), hi(m), lo(m), src(rows), base(rows), high(rows), place(rows), lens(rows))
    end if
    if (more_cells > cells) then
      if (cells > 0) deallocate (qp, kp, vp, zp)
      cells = more_cells + more_cells / 8; allocate (qp(d, cells * heads), zp(d, cells * heads), kp(d, cells * groups), vp(d, cells * groups))
      call clear(c_devloc(qp), SOME * size(qp)); call clear(c_devloc(zp), SOME * size(zp)); call clear(c_devloc(kp), SOME * size(kp)); call clear(c_devloc(vp), SOME * size(vp))
    end if
    if (more_squares > squares) then
      if (squares > 0) deallocate (p, dw, dS, S4)
      squares = more_squares + more_squares / 8; allocate (p(squares), dw(squares), dS(squares), S4(squares))
    end if
  end subroutine

  ! ---- one step: the gradients of all adapters. Text j has len(j) states from number from(j) on; its place among the n tokens of the step is start(j)
  subroutine learn(norm2, normq, normk, scale, from, start, len, count)
    real(sp), device :: norm2(:)
    real(sp), device, allocatable :: normq(:), normk(:)
    real(sp), intent(in) :: scale, count(:)
    integer, intent(in) :: from(:), start(:), len(:)
    real(sp), parameter :: SIMILAR = 0.75                               ! texts sit side by side in the attention if the shortest has this share of the longest at least
    integer :: n, i, j, k, r, t, texts, top, wideg, order(size(len)), one(size(len)), many(size(len)), long(size(len)), at(size(len)), cell(size(len)), packs, all, qk, normed
    integer :: h_src(size(count)), h_base(size(count)), h_high(size(count)), h_place(size(count)), h_lens(size(len)), nq, nk, l
    integer :: h_spans(5, AT_ONCE)
    type(dim3) :: grid
    logical :: own
    real(sp) :: focus
    n = size(count); texts = size(len); qk = g(QKV)%out; r = g(OUTPUT)%r; nq = heads * d; nk = groups * d; l = wide + qk; focus = 1 / sqrt(real(d, sp)); normed = merge(1, 0, allocated(normq))
    own = SOME == 2 .and. texts <= AT_ONCE .and. maxval(len) <= 32 * TILES .and. (d == 64 .or. d == 128)                    ! without NVIDIA's library?
    order = [(j, j=1, texts)]                                           ! the longest first
    do i = 2, texts
      k = order(i); j = i - 1
      do while (j > 0)
        if (len(order(j)) >= len(k)) exit
        order(j + 1) = order(j); j = j - 1
      end do
      order(j + 1) = k
    end do
    if (1.2 * heads * sum(real(len, dp)**2) / SIMILAR**2 > huge(1)) call fail('the texts of one step are too long together')
    i = 1; packs = 0; top = 0; wideg = 0                                ! heights in steps of 8 suit cuBLAS best
    do while (i <= texts)
      packs = packs + 1; one(packs) = i; long(packs) = (len(order(i)) + 7) / 8 * 8; at(packs) = wideg; cell(packs) = top; j = i
      do while (j <= texts)
        t = order(j)
        if (len(t) < SIMILAR * len(order(i))) exit
        h_lens(j) = len(t)
        if (own) h_spans(:, j) = [len(t), start(t) - 1, top, long(packs), wideg + (j - i) * heads * long(packs)**2]
        do k = 0, len(t) - 1; h_src(start(t) + k) = from(t) + k; h_base(start(t) + k) = top; h_high(start(t) + k) = long(packs); h_place(start(t) + k) = k; end do
        top = top + long(packs); j = j + 1
      end do
      many(packs) = j - i; wideg = wideg + (j - i) * heads * long(packs)**2; i = j
    end do
    call make_room(n, top, wideg, r)
    call send_i(src, h_src, n); call send_i(base, h_base, n); call send_i(high, h_high, n); call send_i(place, h_place, n); call send_i(lens, h_lens, texts); call send(c, count, n)
    if (own) call send_i(spans(1, 1), h_spans(1, 1), 5 * texts)
    grid = dim3((maxval(len) + 31) / 32, heads, texts)

    ! there: Q, K, V and the attention. The heads of a group lie side by side, for they look at the same keys
    call gather_crew<<<n, CREW, 0, queue>>>(a, known, src, wide, size(a, 1), l)
    call behind(QKV, n, scale, a, size(a, 1))
    j = 0
    do i = 1, 3
      call product('N', 'N', g(QKV)%each(i), n, r, 1.0, c_devloc(g(QKV)%B(j + 1, (i - 1) * r + 1)), qk, c_devloc(a(wide + (i - 1) * r + 1, 1)), size(a, 1), 0.0, c_devloc(more(j + 1, 1)), qk, .false.)
      j = j + g(QKV)%each(i)
    end do
    call enter_crew<<<dim3((n * heads + SIDE - 1) / SIDE, 1, 1), dim3(32, SIDE, 1), 0, queue>>>(qp, known, more, 0, normq, normed, 1, src, base, high, place, n * heads, heads, d, l, wide, eps)
    call enter_crew<<<dim3((n * groups + SIDE - 1) / SIDE, 1, 1), dim3(32, SIDE, 1), 0, queue>>>(kp, known, more, nq, normk, normed, 1, src, base, high, place, n * groups, groups, d, l, wide, eps)
    call enter_crew<<<dim3((n * groups + SIDE - 1) / SIDE, 1, 1), dim3(32, SIDE, 1), 0, queue>>>(vp, known, more, nq + nk, norm2, 0, 0, src, base, high, place, n * groups, groups, d, l, wide, eps)
    if (own) call rows_crew<<<grid, 4 * 32, 0, queue>>>(qp, d, kp, vp, z, size(z, 1), p, dw, spans, heads, groups, d, focus, 0)
    do i = 1, merge(0, packs, own)
      t = long(i); all = heads / groups * t; j = many(i) * groups
      call products('T', 'N', t, all, d, focus, c_devloc(kp(1, cell(i) * groups + 1)), d, c_devloc(qp(1, cell(i) * heads + 1)), d, c_devloc(S4(at(i) + 1)), t, .true., j)
      call choose_crew<<<t * heads * many(i), CREW, 0, queue>>>(p(at(i) + 1), S4(at(i) + 1), t, heads, lens(one(i)))
      call products('N', 'N', d, all, t, 1.0, c_devloc(vp(1, cell(i) * groups + 1)), d, c_devloc(p(at(i) + 1)), t, c_devloc(zp(1, cell(i) * heads + 1)), d, .false., j)
    end do
    if (.not. own) call carry_crew<<<n, CREW, 0, queue>>>(z, size(z, 1), zp, 0, base, high, place, heads, d)
    call behind(OUTPUT, n, scale, z, size(z, 1)); call large(OUTPUT, .false., n, z, size(z, 1), 0.0, c_devloc(o), size(o, 1), .false.)
    ! the residual sum, and the MLP. lack is mid - goal first, and then the block's output less the goal
    call middle_crew<<<n, CREW, 0, queue>>>(mid, b, lack, s, o, x, goal, src, norm2, wide, size(b, 1), size(o, 1), eps)
    call behind(MLP, n, scale, b, size(b, 1)); call large(MLP, .false., n, b, size(b, 1), 0.0, c_devloc(gu), size(gu, 1), .false.)
    call silu_crew<<<n, 2 * CREW, 0, queue>>>(mm, gu, units, size(mm, 1), size(gu, 1))
    call behind(LAST, n, scale, mm, size(mm, 1)); call large(LAST, .false., n, mm, size(mm, 1), 1.0, c_devloc(lack), wide, .true.)

    ! and back: the gradient at a product's input takes the place of the input itself, which nobody needs any more
    call miss_crew<<<n, CREW, 0, queue>>>(o, lack, c, wide, size(o, 1))
    call learned(LAST, n, scale, mm, size(mm, 1), o, size(o, 1), o(wide + 1, 1), size(o, 1)); call large(LAST, .true., n, o, size(o, 1), 0.0, c_devloc(mm), size(mm, 1), .false.)
    call silu_back_crew<<<n, 2 * CREW, 0, queue>>>(gu, mm, units, size(gu, 1), size(mm, 1))
    call learned(MLP, n, scale, b, size(b, 1), gu, size(gu, 1), gu(2 * units + 1, 1), size(gu, 1)); call large(MLP, .true., n, gu, size(gu, 1), 0.0, c_devloc(b), size(b, 1), .false.)
    call middle_back_crew<<<n, CREW, 0, queue>>>(o, b, mid, lack, s, c, norm2, wide, size(o, 1), size(b, 1))
    call learned(OUTPUT, n, scale, z, size(z, 1), o, size(o, 1), o(wide + 1, 1), size(o, 1)); call large(OUTPUT, .true., n, o, size(o, 1), 0.0, c_devloc(z), size(z, 1), .false.)
    if (own) then
      call rows_crew<<<grid, 4 * 32, 0, queue>>>(z, size(z, 1), vp, kp, zp, d, p, dw, spans, heads, groups, d, focus, 1)               ! zp becomes dq, vp and kp dv and dk
      grid%y = groups; call keys_crew<<<grid, 4 * 32, 0, queue>>>(dw, qp, d, kp, spans, heads, groups, d, focus, 0)
      call keys_crew<<<grid, 4 * 32, 0, queue>>>(p, z, size(z, 1), vp, spans, heads, groups, d, 1.0, 1)
    else
      call carry_crew<<<n, CREW, 0, queue>>>(z, size(z, 1), zp, 1, base, high, place, heads, d)
    end if
    do i = 1, merge(0, packs, own)
      t = long(i); all = heads / groups * t; j = many(i) * groups
      call products('T', 'N', t, all, d, 1.0, c_devloc(vp(1, cell(i) * groups + 1)), d, c_devloc(zp(1, cell(i) * heads + 1)), d, c_devloc(dS(at(i) + 1)), t, .false., j)
      call products('N', 'T', d, t, all, 1.0, c_devloc(zp(1, cell(i) * heads + 1)), d, c_devloc(p(at(i) + 1)), t, c_devloc(vp(1, cell(i) * groups + 1)), d, .false., j)          ! vp is now dv,
      call choose_back_crew<<<t * heads * many(i), CREW, 0, queue>>>(dw(at(i) + 1), dS(at(i) + 1), p(at(i) + 1), t, heads, lens(one(i)))
      call products('N', 'N', d, all, t, focus, c_devloc(kp(1, cell(i) * groups + 1)), d, c_devloc(dw(at(i) + 1)), t, c_devloc(zp(1, cell(i) * heads + 1)), d, .false., j)       ! zp dq,
      call products('N', 'T', d, t, all, focus, c_devloc(qp(1, cell(i) * heads + 1)), d, c_devloc(dw(at(i) + 1)), t, c_devloc(kp(1, cell(i) * groups + 1)), d, .false., j)       ! and kp dk
    end do
    call enter_back_crew<<<dim3((n * heads + SIDE - 1) / SIDE, 1, 1), dim3(32, SIDE, 1), 0, queue>>>(gu, zp, known, more, 0, normq, normed, 1, src, base, high, place, n * heads, heads, d, l, wide, eps)
    call enter_back_crew<<<dim3((n * groups + SIDE - 1) / SIDE, 1, 1), dim3(32, SIDE, 1), 0, queue>>>(gu, kp, known, more, nq, normk, normed, 1, src, base, high, place, n * groups, groups, d, l, wide, eps)
    call enter_back_crew<<<dim3((n * groups + SIDE - 1) / SIDE, 1, 1), dim3(32, SIDE, 1), 0, queue>>>(gu, vp, known, more, nq + nk, norm2, 0, 0, src, base, high, place, n * groups, groups, d, l, wide, eps)
    call learned(QKV, n, scale, a, size(a, 1), gu, qk, s3, 3 * r)
  end subroutine
