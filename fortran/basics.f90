! Teaching texts to a language model by heart, one transformer block at a time: the method of ../c/sweep.c in Fortran.
!
! The model with the text in its prompt is the teacher, the same model without it is the student. Both climb through the
! blocks together. Each block is trained alone until it gives the student the states that it gives the teacher, and the
! next block learns on what the taught one really puts out. No gradient leaves a block, so the way back is one block deep
! and stands here in full (subroutine back).
!
! States have one column for each token: x(wide, tokens). A matrix that learns is W' + s B A, where B (out, rank) and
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
  integer, parameter :: Q = 1, K = 2, V = 3, O = 4, GATE = 5, UP = 6, DOWN = 7
  character(16), parameter :: place(7) = [character(16) :: 'self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', &
                                          'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']
  integer :: wide, units, heads, groups, d, layers     ! d: numbers per head
  real(sp) :: eps
  real(dp) :: theta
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
