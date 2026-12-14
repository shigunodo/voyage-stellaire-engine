! Over the range of the exported tables (export_tables.f90), count which parts of MESA's EOS and opacities are actually used.
! A check for citing only the papers of the microphysics data that are actually used.
!
! Output: for each composition layer, the number of grid points where the fraction (frac) of each part exceeds 0.01, and the maximum frac.
!   EOS: HELM / OPAL_SCVH / FreeEOS / PC / Skye / CMS (i_frac_* returned by MESA's eosDT_get)
!   opacity: lowT (Ferguson et al.) / highT (OPAL Type 1) / Type2 (OPAL C/O-rich compositions) / Compton (Poutanen 2017)
!   conduction: number of points where κ changes by 1 % or more when the correction of Blouin et al. 2020 is turned off
!
! Usage: tools/mesa/export/check_fracs.sh [Z (default 0.014)]

program check_fracs
   use const_def
   use const_lib, only: const_init
   use math_lib
   use chem_def
   use chem_lib
   use eos_def
   use eos_lib
   use kap_def
   use kap_lib
   use utils_lib, only: mesa_error
   implicit none

   integer, parameter :: species = 8
   integer, parameter :: h1 = 1, he3 = 2, he4 = 3, c12 = 4, n14 = 5, o16 = 6, ne20 = 7, mg24 = 8
   real(dp), parameter :: Zref = 0.014d0
   real(dp) :: Z = Zref
   real(dp), parameter :: fz_c12 = 2.4128183525503081d-3/Zref, fz_n14 = 7.0723991865352448d-4/Zref, &
      fz_o16 = 6.5663693516046784d-3/Zref, fz_ne20 = 1.4595170967125256d-3/Zref
   integer, parameter :: nX = 9
   real(dp), parameter :: Xgrid(nX) = [0d0, 0.1d0, 0.2d0, 0.3d0, 0.4d0, 0.5d0, 0.6d0, 0.7d0, 0.8d0]
   integer, parameter :: n_zmet = 4
   real(dp), parameter :: Zmgrid(n_zmet) = [0.1d0, 0.3d0, 0.6d0, 1.0d0]
   ! the same thinned grid as the tables for delivery (stellar pack-tables --stride 2)
   real(dp), parameter :: logT_min = 3.0d0, logT_max = 9.0d0, dlogT = 0.04d0
   real(dp), parameter :: logQ_min = -10.0d0, logQ_max = 5.5d0, dlogQ = 0.1d0
   real(dp), parameter :: logR_min = -8.0d0, logR_max = 4.0d0, dlogR = 0.1d0
   integer, parameter :: neos = 6
   character(len=10), parameter :: eos_names(neos) = [character(len=10) :: 'HELM', 'OPAL_SCVH', 'FreeEOS', 'PC', 'Skye', 'CMS']
   character(len=10), parameter :: kap_names(num_kap_fracs) = [character(len=10) :: 'lowT', 'highT', 'Type2', 'Compton']

   integer, pointer :: chem_id(:), net_iso(:)
   integer :: eos_handle, kap_handle, ierr, k0
   character(len=256) :: zarg
   type(Kap_General_Info), pointer :: rq

   call get_command_argument(1, zarg)
   if (len_trim(zarg) > 0) read (zarg, *) Z
   write (*, '(a,f8.5)') 'Z = ', Z

   ierr = 0
   call const_init('', ierr); call check('const_init')
   call math_init()
   call chem_init('isotopes.data', ierr); call check('chem_init')
   call eos_init('', .true., ierr); call check('eos_init')
   eos_handle = alloc_eos_handle(ierr); call check('alloc_eos_handle')
   call kap_init(.true., '', ierr); call check('kap_init')
   kap_handle = alloc_kap_handle(ierr); call check('alloc_kap_handle')
   call kap_ptr(kap_handle, rq, ierr); call check('kap_ptr')
   rq% Zbase = Z

   allocate (chem_id(species), net_iso(num_chem_isos))
   chem_id = [ih1, ihe3, ihe4, ic12, in14, io16, ine20, img24]
   net_iso = 0
   net_iso(chem_id) = [(k0, k0=1, species)]

   call do_eos()
   call do_kap()

contains

   subroutine check(what)
      character(len=*), intent(in) :: what
      if (ierr /= 0) then
         write (*, *) 'failed: ', what, ierr
         call mesa_error(__FILE__, __LINE__)
      end if
   end subroutine check

   subroutine set_xa(X, xa)
      real(dp), intent(in) :: X
      real(dp), intent(out) :: xa(species)
      xa = 0d0
      xa(h1) = X
      xa(he4) = 1d0 - X - Z
      xa(c12) = fz_c12*Z; xa(n14) = fz_n14*Z; xa(o16) = fz_o16*Z; xa(ne20) = fz_ne20*Z
      xa(mg24) = Z - (xa(c12) + xa(n14) + xa(o16) + xa(ne20))
   end subroutine set_xa

   subroutine set_layer(i, xa)
      integer, intent(in) :: i
      real(dp), intent(out) :: xa(species)
      real(dp) :: dz
      if (i <= nX) then
         call set_xa(Xgrid(i), xa)
      else
         call set_xa(0d0, xa)
         dz = Zmgrid(i - nX) - Z
         xa(c12) = xa(c12) + 0.5d0*dz
         xa(o16) = xa(o16) + 0.5d0*dz
         xa(he4) = 1d0 - sum(xa) + xa(he4)
         xa(he4) = max(0d0, xa(he4))
      end if
   end subroutine set_layer

   integer function npts(lo, hi, d)
      real(dp), intent(in) :: lo, hi, d
      npts = nint((hi - lo)/d) + 1
   end function npts

   subroutine eos_at(xa, logRho, logT, res)
      real(dp), intent(in) :: xa(species), logRho, logT
      real(dp), intent(out) :: res(num_eos_basic_results)
      real(dp) :: d_dlnd(num_eos_basic_results), d_dlnT(num_eos_basic_results)
      real(dp) :: d_dxa(num_eos_d_dxa_results, species)
      call eosDT_get(eos_handle, species, chem_id, net_iso, xa, exp10(logRho), logRho, exp10(logT), logT, &
                     res, d_dlnd, d_dlnT, d_dxa, ierr)
      call check('eosDT_get')
   end subroutine eos_at

   subroutine do_eos()
      integer :: iX, iQ, iT, j, cnt(neos), tot
      real(dp) :: xa(species), logT, logRho, res(num_eos_basic_results), f(neos), fmax(neos)
      write (*, '(a)') 'EOS: layer  points  '//'count(frac>0.01)/max frac for HELM OPAL_SCVH FreeEOS PC Skye CMS'
      do iX = 1, nX + n_zmet
         call set_layer(iX, xa)
         cnt = 0; fmax = 0; tot = 0
         do iQ = 1, npts(logQ_min, logQ_max, dlogQ)
            do iT = 1, npts(logT_min, logT_max, dlogT)
               logT = logT_min + (iT - 1)*dlogT
               logRho = logQ_min + (iQ - 1)*dlogQ + 2d0*logT - 12d0
               call eos_at(xa, logRho, logT, res)
               f = [res(i_frac_HELM), res(i_frac_OPAL_SCVH), res(i_frac_FreeEOS), res(i_frac_PC), res(i_frac_Skye), res(i_frac_CMS)]
               tot = tot + 1
               do j = 1, neos
                  if (f(j) > 0.01d0) cnt(j) = cnt(j) + 1
                  fmax(j) = max(fmax(j), f(j))
               end do
            end do
         end do
         write (*, '(a,i3,i7,6(2x,a,1x,i6,f6.2))') 'EOS', iX, tot, (trim(eos_names(j)), cnt(j), fmax(j), j=1, neos)
      end do
   end subroutine do_eos

   subroutine do_kap()
      integer :: iX, iR, iT, j, cnt(num_kap_fracs), nblouin, tot
      real(dp) :: xa(species), logT, logRho, res(num_eos_basic_results), fmax(num_kap_fracs)
      real(dp) :: kap_fracs(num_kap_fracs), dlnkap_dxa(species), kap, kap0, dk_dd, dk_dT
      do iX = 1, nX + n_zmet
         call set_layer(iX, xa)
         cnt = 0; fmax = 0; nblouin = 0; tot = 0
         do iR = 1, npts(logR_min, logR_max, dlogR)
            do iT = 1, npts(logT_min, logT_max, dlogT)
               logT = logT_min + (iT - 1)*dlogT
               logRho = logR_min + (iR - 1)*dlogR + 3d0*logT - 18d0
               call eos_at(xa, logRho, logT, res)
               rq% use_blouin_conductive_opacities = .true.
               call kap_get(kap_handle, species, chem_id, net_iso, xa, logRho, logT, &
                            res(i_lnfree_e), 0d0, 0d0, res(i_eta), 0d0, 0d0, &
                            kap_fracs, kap, dk_dd, dk_dT, dlnkap_dxa, ierr)
               call check('kap_get')
               rq% use_blouin_conductive_opacities = .false.
               call kap_get(kap_handle, species, chem_id, net_iso, xa, logRho, logT, &
                            res(i_lnfree_e), 0d0, 0d0, res(i_eta), 0d0, 0d0, &
                            kap_fracs, kap0, dk_dd, dk_dT, dlnkap_dxa, ierr)
               call check('kap_get')
               tot = tot + 1
               if (abs(kap/kap0 - 1d0) > 0.01d0) nblouin = nblouin + 1
               do j = 1, num_kap_fracs
                  if (kap_fracs(j) > 0.01d0) cnt(j) = cnt(j) + 1
                  fmax(j) = max(fmax(j), kap_fracs(j))
               end do
            end do
         end do
         write (*, '(a,i3,i7,4(2x,a,1x,i6,f6.2),2x,a,i6)') 'KAP', iX, tot, &
            (trim(kap_names(j)), cnt(j), fmax(j), j=1, num_kap_fracs), 'Blouin(>1%)', nblouin
      end do
   end subroutine do_kap

end program check_fracs
