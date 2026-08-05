"""Age- and family-structured evolutionary model of juvenile help.

The model uses overlapping generations so that:
  - a mother can have several living dependents of different ages at once (stacked dependents);
  - older juveniles (age ≥ independence, still < maturity L) are NET PRODUCERS. In the own-mother family
    route, their production supports younger siblings (same mother) and is credited to their mother’s
    fecundity; this can let the mother carry more overlapping dependents (shorter effective IBI).
  - the learning-window → technology → brain mechanism is preserved: childhood length L = years of
    learning; brain B = knowledge capacity; the cumulative frontier T ratchets only when adults master it.

NON-CIRCULARITY, permitted edges only:
  L → learning years ;  B → knowledge capacity ;  T → return-to-knowledge ;
  juvenile help → younger-sibling survival / maternal fecundity (the own-mother family route).
  Nothing writes B, L, S, or the trait/technology equations directly. The technology↔brain feedback and
  any role for childhood must EMERGE. help_coef=0 and production off gives a plain age-structured demographic model.

Discrete yearly steps; determinism via a single seeded RNG; extinction absorbing.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Optional, Dict
import numpy as np


@dataclass
class ModelParameters:
    # population / space
    n_demes: int = 10
    n_initial: int = 20            # founders per deme
    cap: int = 8000               # hard array capacity (population ceiling; density-regulated below it)
    K_deme: float = 120.0         # soft carrying capacity per deme (density regulation)
    migration: float = 0.02       # per-adult per-year deme move prob

    # traits (evolvable): brain B, childhood length L (age at maturity), social propensity S
    founder_B: float = 5.0
    floor_B: float = 0.5
    ceil_B: float = 100.0
    L_founder_low: float = 3.0
    L_founder_high: float = 6.0
    L_low: float = 2.0
    L_high: float = 40.0
    social_founder_S: float = 0.2
    mu: float = 0.02              # per-birth mutation prob per trait
    mutation_sd_brain: float = 0.06
    mutation_sd_L: float = 1.0
    mutation_sd_social: float = 0.1

    # life history / vital rates (per year)
    max_age: int = 60
    adult_fecundity: float = 0.32    # base prob a mature adult produces an offspring per year
    juv_hazard: float = 0.06         # baseline juvenile per-year mortality
    adult_hazard: float = 0.03       # base adult per-year mortality
    senesce_age: int = 45            # mortality rises after this age
    senesce_coef: float = 0.02       # extra hazard per year beyond senesce_age
    beta: float = 2e-4               # metabolic adult hazard = beta*B^2 (brain cost)

    # learning (per childhood year)
    zeta: float = 0.5                # asocial per-round accretion
    asocial_noise_sd: float = 0.25
    tau: float = 0.9                 # social transmission fidelity
    lam: float = 1.0                 # survival/return per unit knowledge coverage
    fec_knowledge_coef: float = 0.02 # how steeply usable knowledge raises fecundity (the T->fitness return)

    # technology frontier
    max_states: int = 200
    T0: int = 4
    mastery_skill: float = 0.5
    innov_mastery: float = 0.90
    innov_threshold: float = 0.05    # frac of adults mastering frontier to advance T
    tech_growth: bool = True
    tech_value: bool = True
    tech_value_coef: float = 0.10
    knowledge_return_absolute: bool = False   # True: survival return uses absolute score (bigger brain rewarded
                                              # as the frontier grows). False: coverage score/B.

    # JUVENILE HELPERS: production, help→survival, help→fecundity
    help_indep: float = 3.0          # age past which a juvenile is a net producer
    help_prod_coef: float = 1.0      # production per year of post-independence childhood
    help_coef: float = 0.0           # strength of help → younger-sib survival (0 = helpers off)
    help_fec_coef: float = 0.0       # strength of help → maternal fecundity (stacked dependents; 0 = off)
    help_kin: bool = True            # True: own-mother family route; False: pooled across the deme
    care_effectiveness: float = 0.9  # fraction of juvenile hazard help can remove
    help_fec_pooled: bool = True     # pooled routing uses the same maternal-fecundity function
    help_cost_coef: float = 0.0      # cost of helping: producers pay extra hazard proportional to help GIVEN
    # Production competence rises and plateaus after the independence age. The
    # shared surplus is what is produced beyond the helper's own needs. help_prod_saturate=True uses a
    # saturating per-year production (-> total help and cost LINEAR in childhood length), replacing the
    # linear-in-age form (-> total cost QUADRATIC in childhood length, a spurious super-linear penalty on L).
    help_prod_saturate: bool = True  # saturating production is the default
    help_prod_tau: float = 2.0       # years past independence to approach the production plateau
    # Helpers relieve the mother's dependency burden, enabling shorter interbirth
    # intervals that compound across the reproductive career (more offspring -> more future
    # helpers). Modeled as a fecundity return that rises ~linearly with helper capacity relative to the
    # dependent load, rather than saturating at a low ceiling. help_max_fec caps the per-year birth rate.
    compounding_fecundity_return: bool = True
    help_max_fec: float = 0.95       # biological ceiling on per-year fecundity (one birth/year with helpers)

    # Robustness controls.
    # A finite cap tests whether long L evolves when extending L no longer creates
    # unlimited additional helper-years.
    helper_duration_cap: Optional[float] = None
    # 1.0 is maternal-only transmission. 0.5 averages maternal and randomly
    # sampled same-deme adult trait values. This is blending inheritance, not a
    # Mendelian sexual model or a coefficient of genetic relatedness.
    maternal_inheritance_weight: float = 1.0
    # Optional trait-specific weights support tests that separate transmission
    # of brain size (B), maturity timing (L), and social propensity (S). None
    # preserves the shared weight above.
    maternal_inheritance_weight_B: Optional[float] = None
    maternal_inheritance_weight_L: Optional[float] = None
    maternal_inheritance_weight_S: Optional[float] = None

    # experimental clamps (necessity tests): hold a trait fixed at birth
    clamp_L: Optional[float] = None
    clamp_B: Optional[float] = None


def _reflect(x, lo, hi):
    x = np.where(x < lo, 2 * lo - x, x)
    x = np.where(x > hi, 2 * hi - x, x)
    return np.clip(x, lo, hi)


def run(learning_schedule: str, seed: int, years: int, params: Optional[ModelParameters] = None,
        on_year=None, **overrides) -> Dict[str, object]:
    if learning_schedule not in {"ordered", "shuffled"}:
        raise ValueError("learning_schedule must be 'ordered' or 'shuffled'")
    p = params or ModelParameters()
    if overrides:
        p = ModelParameters(**{**asdict(p), **overrides})
    rng = np.random.default_rng(int(seed))
    cap = int(p.cap); ncap = int(p.max_states)
    T = int(p.T0)

    # preallocated per-individual arrays; `alive` masks the live population
    alive = np.zeros(cap, dtype=bool)
    age = np.zeros(cap, dtype=np.int32)
    B = np.zeros(cap, dtype=float)
    L = np.zeros(cap, dtype=float)
    S = np.zeros(cap, dtype=float)
    deme = np.zeros(cap, dtype=np.int32)
    uid = np.zeros(cap, dtype=np.int64)          # unique lineage id
    mother = np.full(cap, -1, dtype=np.int64)    # mother's uid
    k = np.zeros((cap, ncap), dtype=float)
    state = np.zeros(cap, dtype=np.int64)        # current learning state pointer
    next_uid = np.int64(1)

    # ---- seed founders (adults) ----
    nf = min(p.n_demes * p.n_initial, cap)
    idx0 = np.arange(nf)
    alive[idx0] = True
    age[idx0] = int(round(p.L_founder_high)) + 1          # start as young adults
    B[idx0] = p.founder_B
    L[idx0] = rng.uniform(p.L_founder_low, p.L_founder_high, size=nf)
    S[idx0] = p.social_founder_S
    deme[idx0] = np.repeat(np.arange(p.n_demes), p.n_initial)[:nf]
    uid[idx0] = np.arange(1, nf + 1); next_uid = np.int64(nf + 1)
    mother[idx0] = -1

    def _advance_states(cur, Tn):
        if Tn <= 1:
            return np.zeros_like(cur)
        if learning_schedule == "ordered":
            return (cur + 1) % Tn
        off = rng.integers(1, Tn, size=cur.shape[0])
        return (cur + off) % Tn

    T_hist = []
    extinct = False
    cumulative_production = 0.0
    cumulative_survival_help = 0.0
    cumulative_helper_cost_hazard = 0.0
    cumulative_maternal_help = 0.0
    cumulative_expected_birth_gain = 0.0
    cumulative_births = 0
    cumulative_mother_years = 0
    diagnostic_births = 0
    diagnostic_birth_mother_age_sum = 0.0
    years_completed = 0

    for yr in range(int(years)):
        years_completed = yr + 1
        live = np.nonzero(alive)[0]
        n = live.size
        if n == 0:
            extinct = True; break

        Li = np.maximum(np.rint(L[live]).astype(np.int64), 1)
        is_juv = age[live] < Li
        is_adult = ~is_juv
        juv = live[is_juv]
        adult = live[is_adult]

        # ---------- 1. LEARNING (each juvenile does one round per year of childhood) ----------
        if juv.size and T > 0:
            # teacher_best[deme, z] = best adult skill in the deme (the culture)
            teacher_best = np.zeros((p.n_demes, T), dtype=float)
            if adult.size:
                for z in range(T):
                    np.maximum.at(teacher_best[:, z], deme[adult], k[adult, z])
            z = state[juv] % T
            cur_k = k[juv, z]
            sum_k = k[juv, :T].sum(axis=1)
            noise = np.maximum(0.0, rng.normal(1.0, p.asocial_noise_sd, size=juv.size))
            social = rng.random(juv.size) < S[juv]
            proposed = np.where(social, p.tau * teacher_best[deme[juv], z], cur_k + p.zeta * noise)
            proposed = np.maximum(proposed, 0.0)
            allowed = B[juv] - (sum_k - cur_k)               # capacity cap sum_z k <= B
            newv = np.maximum(np.minimum(proposed, allowed), cur_k)
            k[juv, z] = newv
            state[juv] = _advance_states(z, T)

        # ---------- 2. JUVENILE HELP: producers -> younger siblings' survival + maternal fecundity ----------
        # a juvenile is a producer if indep <= age < L; production scales with post-independence years.
        help_recv = np.zeros(n, dtype=float)        # help received per live individual (index into `live`)
        help_cost_recv = None
        fam_help_for_mother = {}                    # mother uid -> total helper production (for fecundity)
        if (p.help_coef > 0.0 or p.help_fec_coef > 0.0) and juv.size:
            jage = age[juv]; jL = Li[is_juv]
            helper_end = jL.astype(float)
            if p.helper_duration_cap is not None:
                helper_end = np.minimum(helper_end, p.help_indep + float(p.helper_duration_cap))
            producer = (jage >= p.help_indep) & (jage < helper_end)
            yrs_past = (jage - p.help_indep + 1).astype(float)     # producer-years since independence
            if p.help_prod_saturate:                               # production plateaus after independence
                prod_year = p.help_prod_coef * (1.0 - np.exp(-yrs_past / max(p.help_prod_tau, 1e-6)))
            else:                                                  # production grows linearly with age
                prod_year = p.help_prod_coef * yrs_past
            prod = np.where(producer, prod_year, 0.0)
            cumulative_production += float(np.sum(prod))
            dependent = jage < p.help_indep         # younger dependents receive help
            if p.help_kin:
                # Own-mother route: group juveniles by mother, pool production, and support dependent siblings.
                mj = mother[juv]
                keys, inv = np.unique(mj, return_inverse=True)
                pool = np.bincount(inv, weights=prod, minlength=keys.size)
                ndep = np.bincount(inv, weights=dependent.astype(float), minlength=keys.size)
                # dependents of family f share family pool
                share = np.zeros(juv.size)
                fam_pool = pool[inv]; fam_ndep = np.maximum(ndep[inv], 1.0)
                share = np.where(dependent, p.help_coef * fam_pool / fam_ndep, 0.0)
                # help to the local juvenile index
                jhelp = share
                # maternal fecundity: pool per mother (keyed by uid)
                for kk, pv in zip(keys, pool):
                    fam_help_for_mother[int(kk)] = float(pv)
            else:
                # Pooled route: distribute production across the deme.
                dpool = np.bincount(deme[juv], weights=prod, minlength=p.n_demes)
                dnjuv = np.maximum(np.bincount(deme[juv], minlength=p.n_demes), 1)
                jhelp = np.where(dependent, p.help_coef * dpool[deme[juv]] / dnjuv[deme[juv]], 0.0)
                # Give the pooled arm the same maternal-fecundity function. Deme
                # production is diluted equally across the deme's reproductive adults.
                if p.help_fec_pooled:
                    # attribute deme production equally to each adult mother in the deme (by uid)
                    adult_deme = deme[live][is_adult]
                    admother_uid = uid[live][is_adult]
                    nmom_deme = np.maximum(np.bincount(adult_deme, minlength=p.n_demes), 1)
                    per_mom = dpool / nmom_deme     # deme production / #mothers in deme
                    for u, dm in zip(admother_uid, adult_deme):
                        fam_help_for_mother[int(u)] = float(per_mom[dm])
            # write help back into help_recv aligned to `live`
            help_recv[is_juv] = jhelp
            cumulative_survival_help += float(np.sum(jhelp))
            # Producers pay an added survival hazard proportional to production.
            if p.help_cost_coef > 0.0:
                prod_cost_juv = np.zeros(juv.size)
                prod_cost_juv[producer] = p.help_cost_coef * prod[producer]
                help_cost_recv = np.zeros(n, dtype=float)
                help_cost_recv[is_juv] = prod_cost_juv
                cumulative_helper_cost_hazard += float(np.sum(prod_cost_juv))
            else:
                help_cost_recv = None

        # ---------- 3. SURVIVAL (juvenile hazard reduced by help; adult metabolic+senescence; density) ----------
        # knowledge-return: adults with more usable knowledge survive better (viability)
        lam_eff = p.lam * (1.0 + p.tech_value_coef * np.log(max(T, 1) / p.T0)) if (p.tech_value and T > p.T0) else p.lam
        score = k[live, :T].sum(axis=1) if T > 0 else np.zeros(n)
        # density regulation per deme (soft carrying capacity)
        dcount = np.bincount(deme[live], minlength=p.n_demes).astype(float)
        dens = np.clip(dcount / p.K_deme, 0.0, None)[deme[live]]

        haz = np.empty(n, dtype=float)
        # juveniles
        jmask = is_juv
        hj = p.juv_hazard * (1.0 - p.care_effectiveness * (1.0 - np.exp(-help_recv[jmask])))
        if help_cost_recv is not None:
            hj = hj + help_cost_recv[jmask]
        haz[jmask] = hj
        # adults: baseline + metabolic + senescence, offset by knowledge return
        amask = is_adult
        meta = p.beta * (B[live][amask] ** 2)
        sen = p.senesce_coef * np.maximum(0, age[live][amask] - p.senesce_age)
        # knowledge return: absolute usable knowledge (a bigger brain unlocks more, so B is rewarded as the
        # frontier grows) vs. normalized coverage score/B.
        denom = 1.0 if p.knowledge_return_absolute else np.maximum(B[live][amask], 1e-9)
        ret = np.exp(-lam_eff * score[amask] / denom)                              # more knowledge -> lower hazard
        haz[amask] = (p.adult_hazard + meta) * ret + sen
        # density-dependent extra mortality (shared)
        haz = haz + 0.05 * np.maximum(dens - 1.0, 0.0)
        haz = np.clip(haz, 0.0, 1.0)
        died = rng.random(n) < haz
        # also die of old age
        died = died | (age[live] >= p.max_age)
        dead_idx = live[died]
        alive[dead_idx] = False

        survivors = live[~died]
        if survivors.size == 0:
            extinct = True; break

        # ---------- 4. REPRODUCTION (mature adults; fecundity modulated by help + density + knowledge) ----------
        sLi = np.maximum(np.rint(L[survivors]).astype(np.int64), 1)
        s_is_adult = age[survivors] >= sLi
        moms = survivors[s_is_adult]
        if moms.size:
            sc = k[moms, :T].sum(axis=1) if T > 0 else np.zeros(moms.size)
            dcount2 = np.bincount(deme[survivors], minlength=p.n_demes).astype(float)
            dens2 = (dcount2 / p.K_deme)[deme[moms]]
            fec = p.adult_fecundity * (1.0 + p.fec_knowledge_coef * sc)   # knowledge raises fecundity (return)
            density_multiplier = np.clip(
                1.0 - 0.7 * np.maximum(dens2 - 1.0, 0.0), 0.05, 1.0)
            fec_without_help = np.clip(
                fec * density_multiplier, 0.0, p.help_max_fec)
            if p.help_fec_coef > 0.0 and fam_help_for_mother:
                mh = np.array([fam_help_for_mother.get(int(u), 0.0) for u in uid[moms]])
                cumulative_maternal_help += float(np.sum(mh))
                if p.compounding_fecundity_return:
                    fec = fec * (1.0 + p.help_fec_coef * mh)               # compounding (linear) IBI shortening
                else:
                    fec = fec * (1.0 + p.help_fec_coef * (1.0 - np.exp(-mh)))   # saturating return
            fec = fec * density_multiplier
            fec = np.clip(fec, 0.0, p.help_max_fec)
            cumulative_expected_birth_gain += float(np.sum(fec - fec_without_help))
            cumulative_mother_years += int(moms.size)
            births = rng.random(moms.size) < fec
            cumulative_births += int(np.sum(births))
            new_moms = moms[births]
            nnew = new_moms.size
            if nnew:
                free = np.nonzero(~alive)[0]
                nnew = min(nnew, free.size)
                if nnew > 0:
                    new_moms = new_moms[:nnew]; slots = free[:nnew]
                    diagnostic_births += int(nnew)
                    diagnostic_birth_mother_age_sum += float(np.sum(age[new_moms]))
                    shared_wmat = float(np.clip(p.maternal_inheritance_weight, 0.0, 1.0))
                    wmat_B = shared_wmat if p.maternal_inheritance_weight_B is None else float(
                        np.clip(p.maternal_inheritance_weight_B, 0.0, 1.0))
                    wmat_L = shared_wmat if p.maternal_inheritance_weight_L is None else float(
                        np.clip(p.maternal_inheritance_weight_L, 0.0, 1.0))
                    wmat_S = shared_wmat if p.maternal_inheritance_weight_S is None else float(
                        np.clip(p.maternal_inheritance_weight_S, 0.0, 1.0))
                    baseB = B[new_moms].copy()
                    baseL = L[new_moms].copy()
                    baseS = S[new_moms].copy()
                    if min(wmat_B, wmat_L, wmat_S) < 1.0:
                        partners = np.empty(nnew, dtype=int)
                        adult_survivors = survivors[s_is_adult]
                        for ii, mom_idx in enumerate(new_moms):
                            pool = adult_survivors[deme[adult_survivors] == deme[mom_idx]]
                            partners[ii] = int(rng.choice(pool)) if pool.size else int(mom_idx)
                        baseB = wmat_B * B[new_moms] + (1.0 - wmat_B) * B[partners]
                        baseL = wmat_L * L[new_moms] + (1.0 - wmat_L) * L[partners]
                        baseS = wmat_S * S[new_moms] + (1.0 - wmat_S) * S[partners]
                    cB = _reflect(np.where(rng.random(nnew) < p.mu,
                                           baseB + rng.normal(0, p.mutation_sd_brain * np.maximum(baseB,1e-6), nnew),
                                           baseB), p.floor_B, p.ceil_B)
                    cL = _reflect(np.where(rng.random(nnew) < p.mu,
                                           baseL + rng.normal(0, p.mutation_sd_L, nnew), baseL),
                                  p.L_low, p.L_high)
                    cS = _reflect(np.where(rng.random(nnew) < p.mu,
                                           baseS + rng.normal(0, p.mutation_sd_social, nnew), baseS),
                                  0.0, 1.0)
                    if p.clamp_L is not None: cL = np.full(nnew, float(p.clamp_L))
                    if p.clamp_B is not None: cB = np.full(nnew, float(p.clamp_B))
                    alive[slots] = True
                    age[slots] = 0
                    B[slots] = cB; L[slots] = cL; S[slots] = cS
                    deme[slots] = deme[new_moms]
                    mother[slots] = uid[new_moms]
                    uid[slots] = next_uid + np.arange(nnew)
                    next_uid += nnew
                    k[slots, :] = 0.0
                    state[slots] = rng.integers(0, max(T, 1), size=nnew)

        # ---------- 5. AGE + MIGRATION + INNOVATION RATCHET ----------
        age[np.nonzero(alive)[0]] += 1
        liveA = np.nonzero(alive)[0]
        if p.n_demes >= 2 and liveA.size:
            mv = (rng.random(liveA.size) < p.migration)
            mi = liveA[mv]
            if mi.size:
                deme[mi] = (deme[mi] + rng.integers(1, p.n_demes, size=mi.size)) % p.n_demes

        if p.tech_growth and T < ncap:
            la = np.nonzero(alive)[0]
            ad = la[age[la] >= np.maximum(np.rint(L[la]).astype(np.int64), 1)]
            if ad.size:
                mastered = (k[ad, :T] >= p.mastery_skill).sum(axis=1)
                frontier_masters = mastered >= (p.innov_mastery * T)
                if frontier_masters.mean() >= p.innov_threshold:
                    T += 1

        la = np.nonzero(alive)[0]
        npop = la.size
        Lc = np.maximum(np.rint(L[la]).astype(np.int64), 1)
        ad = la[age[la] >= Lc]
        rec = {
            "year": yr, "T": T, "pop": int(npop),
            "n_adult": int(ad.size),
            "mean_L": float(np.mean(L[la])) if npop else float("nan"),
            "mean_L_adult": float(np.mean(L[ad])) if ad.size else float("nan"),  # same denominator as B
            "mean_B": float(np.mean(B[ad])) if ad.size else float("nan"),
            "mean_S": float(np.mean(S[la])) if npop else float("nan"),
            "mean_age": float(np.mean(age[la])) if npop else float("nan"),
            "mean_maternal_age_at_birth": (
                diagnostic_birth_mother_age_sum / max(diagnostic_births, 1)
            ),
            "maternal_generation_count_equivalent": (
                float(years_completed)
                / max(diagnostic_birth_mother_age_sum / max(diagnostic_births, 1), 1e-9)
            ),
        }
        T_hist.append((yr, T, npop))
        if on_year is not None and (yr % 1 == 0):
            on_year(yr, rec)

    la = np.nonzero(alive)[0]
    npop = la.size
    is_ext = bool(npop == 0) or extinct
    Lc = np.maximum(np.rint(L[la]).astype(np.int64), 1) if npop else np.array([])
    ad = la[age[la] >= Lc] if npop else np.array([], dtype=int)
    def m(x): return float(np.mean(x)) if len(x) else float("nan")
    return {
        "learning_schedule": learning_schedule, "seed": int(seed), "years": int(years),
        "extinct": is_ext, "total_pop": int(npop), "n_adult": int(ad.size),
        "T_final": int(T), "T0": int(p.T0),
        "mean_B": m(B[ad]) if not is_ext else float("nan"),
        "mean_L": m(L[la]) if not is_ext else float("nan"),
        "mean_L_adult": m(L[ad]) if not is_ext else float("nan"),  # same denominator as mean_B
        "mean_S": m(S[la]) if not is_ext else float("nan"),
        "mean_score": (m(k[ad, :T].sum(axis=1)) if (not is_ext and ad.size) else float("nan")),
        "production_per_year": cumulative_production / max(years_completed, 1),
        "survival_help_per_year": cumulative_survival_help / max(years_completed, 1),
        "helper_cost_hazard_per_year": cumulative_helper_cost_hazard / max(years_completed, 1),
        "maternal_help_per_mother_year": cumulative_maternal_help / max(cumulative_mother_years, 1),
        "expected_birth_gain_per_mother_year": cumulative_expected_birth_gain / max(cumulative_mother_years, 1),
        "births_per_mother_year": cumulative_births / max(cumulative_mother_years, 1),
        "mean_maternal_age_at_birth": (
            diagnostic_birth_mother_age_sum / max(diagnostic_births, 1)
        ),
        "maternal_generation_count_equivalent": (
            float(years_completed)
            / max(diagnostic_birth_mother_age_sum / max(diagnostic_births, 1), 1e-9)
        ),
        "T_hist": T_hist,
    }
