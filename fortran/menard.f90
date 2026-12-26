! ---------------------------------------------------------------- texts on their way through the blocks, and the lesson
module lessons
  use basics
  use files
  use blocks
  implicit none
  integer, parameter :: PER_STEP = 8, MOST = 4096       ! pieces of ordinary text in each step; tokens that climb at a time
  type states
    real(sp), allocatable :: h(:, :)
    integer, allocatable :: start(:), len(:)
  end type
contains
  function new_states(len) result(s)
    integer, intent(in) :: len(:)
    type(states) :: s
    integer :: i
    allocate (s%start(size(len)), s%h(wide, sum(len)))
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
    type(states), intent(in), target :: x, y, px, py
    real(sp), intent(in) :: w(:), pw(:), rate
    real(dp), intent(in) :: weight
    integer, intent(in) :: steps, batch
    integer :: N, each, s, p, j, i, left, k, spare, rows, before, texts
    integer, dimension(min(batch, size(x%len)) + PER_STEP) :: part, from, start, len       ! of each text in the step
    integer, allocatable :: order(:)
    real(sp), allocatable :: c(:)
    real(sp) :: now
    real(dp) :: rise
    N = size(x%len); each = min(batch, N); left = 0
    order = [(i, i=1, N)]
    k = maxval(x%len) * each
    if (size(px%len) > 0) k = k + PER_STEP * maxval(px%len)
    allocate (c(k))
    call prepare(b, x%h, y%h, px%h, py%h)               ! a card keeps what the steps are taken from
    do s = 1, steps
      rows = 0; texts = 0
      do p = 1, merge(2, 1, size(px%len) > 0)
        before = rows
        do j = 1, merge(each, PER_STEP, p == 1)
          if (p == 1) then                              ! a new round starts with a step: no text is twice in one
            if (j == 1 .and. left < each) then
              left = N
              do i = N, 2, -1
                k = below(i) + 1; spare = order(i); order(i) = order(k); order(k) = spare
              end do
            end if
            i = order(left); left = left - 1
            call take(x, w)
          else
            i = below(size(px%len)) + 1
            call take(px, pw)
          end if
        end do
        c(before + 1:rows) = c(before + 1:rows) * real(merge(1.0_dp, weight, p == 1) / (rows - before), sp)
      end do
      call learn(b, part(:texts), from(:texts), start(:texts), len(:texts), c(:rows))
      rise = merge(s / 30.0_dp, 1.0_dp, s <= 30)
      now = real(rate * rise * (1 - 0.95_dp * (s - 1) / steps), sp)
      call improve(b, now, s)
    end do
  contains
    subroutine take(a, u)                               ! text i of a joins the step
      type(states), intent(in) :: a
      real(sp), intent(in) :: u(:)
      texts = texts + 1; part(texts) = p; from(texts) = a%start(i); start(texts) = rows + 1; len(texts) = a%len(i)
      c(rows + 1:rows + a%len(i)) = u(a%start(i):a%start(i) + a%len(i) - 1); rows = rows + a%len(i)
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
  type pair
    real(sp), allocatable :: A(:, :), B(:, :)
  end type
  type(item), allocatable :: it(:)
  type(states) :: teacher, student, target, keep, kept, untaught
  type(block), target :: b
  type(pair), allocatable :: learned(:, :)
  real(sp), allocatable :: embed(:), w(:), wk(:), e(:)
  integer, allocatable :: windows(:, :)
  character(:), allocatable :: config, lesson, out
  integer :: N, plain, i, r, L, u, first, last, steps, batch, rank, seed, a, t
  integer(i8) :: clock0, clock1, rate_count
  real(sp) :: rate
  real(dp) :: weight, left, missing, moved
  character(200) :: arg
  integer :: how

  if (command_argument_count() < 11) call fail('usage: menard MODEL_FOLDER LESSON OUTPUT_FOLDER STEPS BATCH RANK RATE WEIGHT FIRST'// &
                                               ' LAST SEED [tf32|brief]'//achar(10)//'LESSON: from ../c/sweep ... --tokens-to LESSON')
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
  call get_command_argument(12, arg); how = merge(1, 0, arg == 'tf32') + merge(2, 0, arg == 'brief')

  config = whole_file(folder//'/config.json')
  if (len(config) == 0) call fail('no config.json in '//folder)
  wide = int(number(config, 'hidden_size', 0.0_dp)); units = int(number(config, 'intermediate_size', 0.0_dp))
  heads = int(number(config, 'num_attention_heads', 0.0_dp)); groups = int(number(config, 'num_key_value_heads', real(heads, dp)))
  d = int(number(config, 'head_dim', real(wide / heads, dp))); layers = int(number(config, 'num_hidden_layers', 0.0_dp))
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
      call fast(how)                                    ! a card may round the factors of its products: tf32 to 10 binary digits, brief to 7
      call teach(b, student, target, w, kept, keep, wk, weight, steps, batch, rate)
      call fast(0)
    end if
    call climb(b, student); if (L >= first .and. plain > 0) call climb(b, kept)
    left = mean_error(student); moved = 0
    if (L >= first .and. plain > 0) moved = sum(real(sizes(kept%h, keep%h) * wk, dp)) / size(wk)
    call system_clock(clock1)
    print '("block ",i2," of ",i0,": error left ",f0.5," of ",f0.4,", ordinary text moved ",f0.5,", ",f0.1," s")', &
      L, layers, left, missing, moved, real(clock1 - clock0, dp) / rate_count
    flush (6)
    if (L >= first .and. L <= last) then                ! the next block starts without this one's adapter
      do i = 1, 7; call give(b, i, learned(i, L)%A, learned(i, L)%B); end do
    end if
  end do
  call judge()
  call write_adapters()

contains
  function word(id) result(v)                           ! tokens are counted from 0
    integer, intent(in) :: id
    real(sp), allocatable :: v(:)                       ! v(wide) makes nvfortran 26.11 stumble
    v = embed(int(id, i8) * wide + 1:int(id + 1, i8) * wide)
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
    real(sp), allocatable :: head(:), x(:, :), score(:, :), scales(:)
    integer :: right, all, exact, i, good, f, v
    call tensor('model.norm.weight', scales)
    call tensor('lm_head.weight', head)
    if (.not. allocated(head)) head = embed
    v = size(head) / wide; right = 0; all = 0; exact = 0
    do i = 1, N
      a = it(i)%answer; t = size(it(i)%seen) - a; f = student%start(i) + a - 1
      x = student%h(:, f:f + t - 1)                     ! the state of the token before names the next one
      do r = 1, t; x(:, r) = scales * x(:, r) / sqrt(sum(x(:, r)**2) / wide + eps); end do
      if (allocated(score)) deallocate (score)
      allocate (score(v, t))
      call sgemm('T', 'N', v, t, wide, 1.0, head, wide, x, wide, 0.0, score, v)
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
