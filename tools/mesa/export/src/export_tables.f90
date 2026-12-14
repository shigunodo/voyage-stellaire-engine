! Call MESA's eos / kap / rates modules directly and export the tables for stellar-core.
!
! Output (all raw little-endian f64 binaries; the grid definitions are written to *.json):
!   eos.bin  : 8 values in the order (iX, ilogQ, ilogT)
!              lnPgas, dlnPgas/dlnRho, dlnPgas/dlnT, lnEgas, dlnEgas/dlnRho, dlnEgas/dlnT, lnfree_e, eta
!              * radiation is excluded (added analytically on the Rust side). logQ = logRho - 2 logT + 12
!   kap.bin  : 3 values in the order (iX, ilogR, ilogT)  log10(kappa), dlnkap/dlnRho, dlnkap/dlnT
!              logR = logRho - 3 logT + 18
!   rates.bin: log10(raw rate) on the logT grid for each reaction. Metadata in rates.json
!   neu.bin  : 3 values in the order (ilayer, ilogRho, ilogT)  log10(eps_nu + 1e-10), dlog10/dlnT, dlog10/dlnRho
!              thermal neutrinos (Itoh et al. 1996, MESA neu). Layers are He (abar 4) and C/O (equal parts)
!
! Composition: the main layers vary X at fixed metallicity Z (Z is the second argument; default 0.014; 0.001 for the population II cluster grid).
! The metal mixture follows the initial ratios of the MESA reference run (basic.net, GS98) (the same ratios for any Z).
! He3 is 0, Y = 1 - X - Z.
! In addition, layers with X = 0 for each "metallicity Zm" are kept for cores after He burning (EOS and opacity).
! The added metals (Zm - Z) are equal parts of C and O. For opacity, MESA's Type2 tables are used in that case.
!
! Usage: tools/mesa/export/build_and_run.sh <output dir> [Z]

program export_tables
   use const_def
   use const_lib, only: const_init
   use math_lib
   use chem_def
   use chem_lib
   use eos_def
   use eos_lib
   use kap_def
   use kap_lib
   use rates_def
   use rates_lib
   use utils_lib, only: mesa_error
   implicit none

   integer, parameter :: species = 8
   integer, parameter :: h1 = 1, he3 = 2, he4 = 3, c12 = 4, n14 = 5, o16 = 6, ne20 = 7, mg24 = 8
   real(dp), parameter :: Zref = 0.014d0
   real(dp) :: Z = Zref
   ! metal mixture (mass fraction / Z): from the initial central composition of the MESA 1M_MS reference run (Z = 0.014)
   real(dp), parameter :: fz_c12 = 2.4128183525503081d-3/Zref, fz_n14 = 7.0723991865352448d-4/Zref, &
      fz_o16 = 6.5663693516046784d-3/Zref, fz_ne20 = 1.4595170967125256d-3/Zref
   integer, parameter :: nX = 9
   real(dp), parameter :: Xgrid(nX) = [0d0, 0.1d0, 0.2d0, 0.3d0, 0.4d0, 0.5d0, 0.6d0, 0.7d0, 0.8d0]
   integer, parameter :: n_zmet = 4
   real(dp), parameter :: Zmgrid(n_zmet) = [0.1d0, 0.3d0, 0.6d0, 1.0d0]
   real(dp), parameter :: nlogT_min = 7.0d0, nlogT_max = 9.6d0, ndlogT = 0.02d0
   real(dp), parameter :: nlogRho_min = -2.0d0, nlogRho_max = 10.0d0, ndlogRho = 0.05d0

   real(dp), parameter :: logT_min = 3.0d0, logT_max = 9.0d0, dlogT = 0.02d0
   real(dp), parameter :: logQ_min = -10.0d0, logQ_max = 5.5d0, dlogQ = 0.05d0
   ! The upper limit of logR is 4 to include degenerate cores (close to white dwarfs). Outside the OPAL tables MESA
   ! fills in by blending the edge values with electron conduction (Cassisi 2007) (the region where conduction dominates)
   real(dp), parameter :: logR_min = -8.0d0, logR_max = 4.0d0, dlogR = 0.05d0
   real(dp), parameter :: rlogT_min = 5.0d0, rlogT_max = 9.6d0, rdlogT = 0.01d0

   integer, pointer :: chem_id(:), net_iso(:)
   integer :: eos_handle, kap_handle, ierr, k0
   character(len=256) :: outdir, zarg
   type(Kap_General_Info), pointer :: rq

   call get_command_argument(1, outdir)
   if (len_trim(outdir) == 0) outdir = '.'
   call get_command_argument(2, zarg)
   if (len_trim(zarg) > 0) read (zarg, *) Z
   write (*, *) 'Z = ', Z

   ierr = 0
   call const_init('', ierr); call check('const_init')
   call math_init()
   call chem_init('isotopes.data', ierr); call check('chem_init')
   call eos_init('', .true., ierr); call check('eos_init')
   eos_handle = alloc_eos_handle(ierr); call check('alloc_eos_handle')
   call kap_init(.true., '', ierr); call check('kap_init')
   kap_handle = alloc_kap_handle(ierr); call check('alloc_kap_handle')
   call kap_ptr(kap_handle, rq, ierr); call check('kap_ptr')
   rq% Zbase = Z  ! same as the reference run inlist (Zbase = 0.014)
   call rates_init('reactions.list', '', 'rate_tables', .false., .false., '', '', '', ierr)
   call check('rates_init')

   allocate (chem_id(species), net_iso(num_chem_isos))
   chem_id = [ih1, ihe3, ihe4, ic12, in14, io16, ine20, img24]
   net_iso = 0
   net_iso(chem_id) = [(k0, k0=1, species)]

   call do_eos()
   call do_kap()
   call do_rates()
   call do_neu()
   write (*, *) 'done'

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

   ! composition of layer i: 1..nX are the main layers (Z = 0.014, X = Xgrid), followed by X = 0 with metallicity Zmgrid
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

   subroutine write_zmgrid(u)
      integer, intent(in) :: u
      integer :: i
      character(len=512) :: line
      character(len=32) :: buf
      line = '  "Zm": ['
      do i = 1, n_zmet
         write (buf, '(f6.3)') Zmgrid(i)
         line = trim(line)//trim(adjustl(buf))
         if (i < n_zmet) line = trim(line)//', '
      end do
      write (u, '(a)') trim(line)//'],'
   end subroutine write_zmgrid

   subroutine write_xgrid(u)
      integer, intent(in) :: u
      integer :: i
      character(len=512) :: line
      character(len=32) :: buf
      line = '  "X": ['
      do i = 1, nX
         write (buf, '(f6.3)') Xgrid(i)
         line = trim(line)//trim(adjustl(buf))
         if (i < nX) line = trim(line)//', '
      end do
      write (u, '(a)') trim(line)//'],'
   end subroutine write_xgrid

   integer function npts(lo, hi, d)
      real(dp), intent(in) :: lo, hi, d
      npts = nint((hi - lo)/d) + 1
   end function npts

   subroutine eval_eos(xa, logRho, logT, out8)
      real(dp), intent(in) :: xa(species), logRho, logT
      real(dp), intent(out) :: out8(8)
      real(dp) :: res(num_eos_basic_results), d_dlnd(num_eos_basic_results), d_dlnT(num_eos_basic_results)
      real(dp) :: d_dxa(num_eos_d_dxa_results, species)
      real(dp) :: Rho, T, E, Erad
      Rho = exp10(logRho); T = exp10(logT)
      call eosDT_get(eos_handle, species, chem_id, net_iso, xa, Rho, logRho, T, logT, &
                     res, d_dlnd, d_dlnT, d_dxa, ierr)
      call check('eosDT_get')
      E = exp(res(i_lnE))
      Erad = crad*T*T*T*T/Rho
      out8(1) = res(i_lnPgas)
      out8(2) = d_dlnd(i_lnPgas)
      out8(3) = d_dlnT(i_lnPgas)
      ! E_gas = E - E_rad,  dE_rad/dlnRho = -E_rad,  dE_rad/dlnT = 4 E_rad
      out8(4) = log(E - Erad)
      out8(5) = (E*d_dlnd(i_lnE) + Erad)/(E - Erad)
      out8(6) = (E*d_dlnT(i_lnE) - 4d0*Erad)/(E - Erad)
      out8(7) = res(i_lnfree_e)
      out8(8) = res(i_eta)
   end subroutine eval_eos

   subroutine do_eos()
      integer :: iX, iQ, iT, nT, nQ, u
      real(dp) :: xa(species), logT, logQ, logRho, out8(8)
      nT = npts(logT_min, logT_max, dlogT); nQ = npts(logQ_min, logQ_max, dlogQ)
      open (newunit=u, file=trim(outdir)//'/eos.bin', access='stream', form='unformatted', status='replace')
      do iX = 1, nX + n_zmet
         call set_layer(iX, xa)
         do iQ = 1, nQ
            logQ = logQ_min + (iQ - 1)*dlogQ
            do iT = 1, nT
               logT = logT_min + (iT - 1)*dlogT
               logRho = logQ + 2d0*logT - 12d0
               call eval_eos(xa, logRho, logT, out8)
               write (u) out8
            end do
         end do
         write (*, *) 'eos layer', iX
      end do
      close (u)
      open (newunit=u, file=trim(outdir)//'/eos.json', status='replace')
      write (u, '(a)') '{'
      write (u, '(a,f8.5,a)') '  "Z": ', Z, ','
      call write_xgrid(u)
      call write_zmgrid(u)
      write (u, '(a,f8.3,a,f8.3,a,i6,a)') '  "logT": {"min": ', logT_min, ', "step": ', dlogT, ', "n": ', nT, '},'
      write (u, '(a,f8.3,a,f8.3,a,i6,a)') '  "logQ": {"min": ', logQ_min, ', "step": ', dlogQ, ', "n": ', nQ, '},'
      write (u, '(a)') '  "order": ["X", "logQ", "logT"],'
      write (u, '(a)') '  "fields": ["lnPgas", "dlnPgas_dlnRho", "dlnPgas_dlnT", "lnEgas", '// &
         '"dlnEgas_dlnRho", "dlnEgas_dlnT", "lnfree_e", "eta"]'
      write (u, '(a)') '}'
      close (u)
   end subroutine do_eos

   subroutine do_kap()
      integer :: iX, iR, iT, nT, nR, u
      real(dp) :: xa(species), logT, logR, logRho, out8(8), kap, dk_dd, dk_dT
      real(dp) :: kap_fracs(num_kap_fracs), dlnkap_dxa(species)
      nT = npts(logT_min, logT_max, dlogT); nR = npts(logR_min, logR_max, dlogR)
      open (newunit=u, file=trim(outdir)//'/kap.bin', access='stream', form='unformatted', status='replace')
      do iX = 1, nX + n_zmet
         call set_layer(iX, xa)
         do iR = 1, nR
            logR = logR_min + (iR - 1)*dlogR
            do iT = 1, nT
               logT = logT_min + (iT - 1)*dlogT
               logRho = logR + 3d0*logT - 18d0
               call eval_eos(xa, logRho, logT, out8)  ! free_e and eta (for the Compton scattering correction)
               call kap_get(kap_handle, species, chem_id, net_iso, xa, logRho, logT, &
                            out8(7), 0d0, 0d0, out8(8), 0d0, 0d0, &
                            kap_fracs, kap, dk_dd, dk_dT, dlnkap_dxa, ierr)
               call check('kap_get')
               write (u) log10(kap), dk_dd, dk_dT
            end do
         end do
         write (*, *) 'kap layer', iX
      end do
      close (u)
      open (newunit=u, file=trim(outdir)//'/kap.json', status='replace')
      write (u, '(a)') '{'
      write (u, '(a,f8.5,a)') '  "Z": ', Z, ','
      call write_xgrid(u)
      call write_zmgrid(u)
      write (u, '(a,f8.3,a,f8.3,a,i6,a)') '  "logT": {"min": ', logT_min, ', "step": ', dlogT, ', "n": ', nT, '},'
      write (u, '(a,f8.3,a,f8.3,a,i6,a)') '  "logR": {"min": ', logR_min, ', "step": ', dlogR, ', "n": ', nR, '},'
      write (u, '(a)') '  "order": ["X", "logR", "logT"],'
      write (u, '(a)') '  "fields": ["log10_kap", "dlnkap_dlnRho", "dlnkap_dlnT"]'
      write (u, '(a)') '}'
      close (u)
   end subroutine do_kap

   subroutine do_rates()
      integer, parameter :: nr = 33
      character(len=32), parameter :: names(nr) = [character(len=32) :: &
         'rpp_to_he3', 'rpep_to_he3', 'r_he3_he3_to_h1_h1_he4', 'r34_pp2', 'r34_pp3', 'r_h1_he3_wk_he4', &
         'rc12_to_n14', 'rn14_to_c12', 'rn14_to_o16', 'ro16_to_n14', &
         'r_he4_he4_he4_to_c12', 'r_c12_ag_o16', 'rc12ap_to_o16', 'rn14ag_lite', &
         'r_o16_ag_ne20', 'ro16ap_to_ne20', 'r_ne20_ag_mg24', 'rne20ap_to_mg24', &
         'rbe7ec_li7_aux', 'rbe7pg_b8_aux', 'rn14pg_aux', 'rn15pg_aux', 'rn15pa_aux', &
         'ro16ap_aux', 'rf19pg_aux', 'rf19pa_aux', 'rne20ap_aux', 'rna23pg_aux', 'rna23pa_aux', &
         'rc12ap_aux', 'ro16gp_aux', 'r1212', 'r1216_to_mg24']
      integer :: i, j, k, ir, n, u, ok(nr)
      real(dp) :: logT, temp, raw
      type(T_Factors), target :: tf_t
      type(T_Factors), pointer :: tf
      character(len=4096) :: line
      character(len=64) :: buf
      tf => tf_t
      n = npts(rlogT_min, rlogT_max, rdlogT)
      open (newunit=u, file=trim(outdir)//'/rates.bin', access='stream', form='unformatted', status='replace')
      do i = 1, nr
         ir = rates_reaction_id(trim(names(i)))
         if (ir <= 0) then
            write (*, *) 'unknown reaction ', trim(names(i)); stop 1
         end if
         ok(i) = 1
         do k = 1, n
            logT = rlogT_min + (k - 1)*rdlogT
            temp = exp10(logT)
            call eval_tfactors(tf, logT, temp)
            call get_raw_rate(ir, temp, tf, raw, ierr)
            if (ierr /= 0) then
               ok(i) = 0; raw = 0d0; ierr = 0
            end if
            write (u) log10(max(raw, 1d-300))
         end do
      end do
      close (u)
      open (newunit=u, file=trim(outdir)//'/rates.json', status='replace')
      write (u, '(a)') '{'
      write (u, '(a,f8.3,a,f8.3,a,i6,a)') '  "logT": {"min": ', rlogT_min, ', "step": ', rdlogT, ', "n": ', n, '},'
      write (u, '(a)') '  "note": "rates.bin holds log10(raw rate) for each reaction, each as long as the logT grid. '// &
         'The actual rate is raw * Ye^ye_exp * rho^rho_exp (same as MESA rates_support)",'
      write (u, '(a)') '  "reactions": ['
      do i = 1, nr
         ir = rates_reaction_id(trim(names(i)))
         line = '    {"name": "'//trim(names(i))//'"'
         write (buf, '(es22.14)') std_reaction_Qs(ir); line = trim(line)//', "Q_MeV": '//trim(adjustl(buf))
         write (buf, '(es22.14)') std_reaction_neuQs(ir); line = trim(line)//', "Qneu_MeV": '//trim(adjustl(buf))
         write (buf, '(i2)') reaction_ye_rho_exponents(1, ir); line = trim(line)//', "ye_exp": '//trim(adjustl(buf))
         write (buf, '(i2)') reaction_ye_rho_exponents(2, ir); line = trim(line)//', "rho_exp": '//trim(adjustl(buf))
         write (buf, '(i2)') ok(i); line = trim(line)//', "ok": '//trim(adjustl(buf))
         line = trim(line)//', "inputs": ['
         do j = 1, max_num_reaction_inputs
            if (reaction_inputs(2*j - 1, ir) == 0) exit
            write (buf, '(i2)') reaction_inputs(2*j - 1, ir)
            if (j > 1) line = trim(line)//', '
            line = trim(line)//'['//trim(adjustl(buf))//', "'//trim(chem_isos% name(reaction_inputs(2*j, ir)))//'"]'
         end do
         line = trim(line)//'], "outputs": ['
         do j = 1, max_num_reaction_outputs
            if (reaction_outputs(2*j - 1, ir) == 0) exit
            write (buf, '(i2)') reaction_outputs(2*j - 1, ir)
            if (j > 1) line = trim(line)//', '
            line = trim(line)//'['//trim(adjustl(buf))//', "'//trim(chem_isos% name(reaction_outputs(2*j, ir)))//'"]'
         end do
         line = trim(line)//']}'
         if (i < nr) line = trim(line)//','
         write (u, '(a)') trim(line)
      end do
      write (u, '(a)') '  ]'
      write (u, '(a)') '}'
      close (u)
   end subroutine do_rates

   subroutine do_neu()
      use neu_def
      use neu_lib, only: neu_get
      integer :: il, iD, iT, nT, nD, u
      real(dp) :: logT, logRho, T, Rho, abar(2), zbar(2), loss(num_neu_rvs), sources(num_neu_types, num_neu_rvs)
      real(dp) :: v
      logical :: flags(num_neu_types)
      real(dp), parameter :: floor = 1d-10
      ! He and C/O (equal parts by mass: 1/abar = 0.5/12 + 0.5/16)
      abar = [4d0, 1d0/(0.5d0/12d0 + 0.5d0/16d0)]
      zbar = [2d0, abar(2)*(0.5d0*6d0/12d0 + 0.5d0*8d0/16d0)]
      flags = .true.
      nT = npts(nlogT_min, nlogT_max, ndlogT); nD = npts(nlogRho_min, nlogRho_max, ndlogRho)
      open (newunit=u, file=trim(outdir)//'/neu.bin', access='stream', form='unformatted', status='replace')
      do il = 1, 2
         do iD = 1, nD
            logRho = nlogRho_min + (iD - 1)*ndlogRho
            do iT = 1, nT
               logT = nlogT_min + (iT - 1)*ndlogT
               T = exp10(logT); Rho = exp10(logRho)
               call neu_get(T, logT, Rho, logRho, abar(il), zbar(il), 7.5d0, flags, loss, sources, ierr)
               call check('neu_get')
               v = loss(ineu) + floor
               write (u) log10(v), loss(idneu_dT)*T/(v*ln10), loss(idneu_dRho)*Rho/(v*ln10)
            end do
         end do
      end do
      close (u)
      open (newunit=u, file=trim(outdir)//'/neu.json', status='replace')
      write (u, '(a)') '{'
      write (u, '(a)') '  "layers": ["he4", "co"],'
      write (u, '(a,f8.4,a,f8.4,a)') '  "abar": [', abar(1), ', ', abar(2), '],'
      write (u, '(a,f8.4,a,f8.4,a)') '  "zbar": [', zbar(1), ', ', zbar(2), '],'
      write (u, '(a,es10.2,a)') '  "floor": ', floor, ','
      write (u, '(a,f8.3,a,f8.3,a,i6,a)') '  "logT": {"min": ', nlogT_min, ', "step": ', ndlogT, ', "n": ', nT, '},'
      write (u, '(a,f8.3,a,f8.3,a,i6,a)') '  "logRho": {"min": ', nlogRho_min, ', "step": ', ndlogRho, ', "n": ', nD, '},'
      write (u, '(a)') '  "order": ["layer", "logRho", "logT"],'
      write (u, '(a)') '  "fields": ["log10_eps_nu_plus_floor", "dlog10_dlnT", "dlog10_dlnRho"]'
      write (u, '(a)') '}'
      close (u)
   end subroutine do_neu

end program export_tables
