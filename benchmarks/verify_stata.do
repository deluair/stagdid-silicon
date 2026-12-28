* Reproducible StataNow SE verification script for stagdid-silicon.
* Requires: csdid (v1.81+) and did_imputation installed in Stata.
* Usage:
*   stata-se -b do benchmarks/verify_stata.do <mpdta.dta> <baci_wto_60k.dta>

args mpdta_path baci_path
set more off
set type double

* --- Part 1: Canonical mpdta (500 US counties x 5 years, 2003-2007) ---
use "`mpdta_path'", clear
timer clear 1
timer on 1
csdid lemp lpop, ivar(countyreal) time(year) gvar(first_treat) method(drimp) wboot reps(9999) rseed(42)
estat simple
matrix M_SIMP = r(table)
estat event
timer off 1
timer list 1

display "MPDTA_DRIMP_SIMPLE_B=" %21.17f M_SIMP[1,1]
display "MPDTA_DRIMP_SIMPLE_SE=" %21.17f M_SIMP[2,1]

* BJS (2024) imputation DiD on mpdta
use "`mpdta_path'", clear
replace first_treat = . if first_treat == 0
timer clear 2
timer on 2
did_imputation lemp countyreal year first_treat, horizons(0/3)
timer off 2
timer list 2

* --- Part 2: Rebuilt Genuine 60k CEPII BACI HS96 V202601 x WTO Panel ---
if "`baci_path'" != "" {
    use "`baci_path'", clear
    timer clear 3
    timer on 3
    csdid log_exports log_exports_2003, ivar(unit_id) time(year) gvar(first_treat) method(drimp) wboot reps(9999) rseed(42)
    estat simple
    matrix B_SIMP = r(table)
    estat event
    timer off 3
    timer list 3
    display "BACI_DRIMP_SIMPLE_B=" %21.17f B_SIMP[1,1]
    display "BACI_DRIMP_SIMPLE_SE=" %21.17f B_SIMP[2,1]
}
