# NeSy_RL Training & Testing Pipelines

Nursing-home allocation with a 7-day rolling lookahead. Each box states what is computed at that step and the equations used, with the values set in `config.py`. Training runs when `RETRAIN_POLICY = True` (or no saved policy exists); testing is `main.py` (one 14-day world, daily comparison log) and `evaluate.py` (20 worlds × 14 days).

Stochastic environment Symbolic rules Neural network (PPO actor–critic) Optimisation / solver Evaluation & output

## Shared model (used by both pipelines)

Patients p with location l_p (0 = home / waiting list), preferred home n\*\_p, urgency k_p and waiting time w_p; homes n = 1..4 with free beds c_n(t) and occupied beds o_n(t).

Environment

### Stochastic world (one day, Δ = 1)

\\\[\\mu_n=\\tfrac{1}{\\mathrm{LOS}\_n},\\;\\; \\mathrm{LOS}=(18,26,34,42)\\text{ d}\\\]

\\\[\\lambda=\\rho B\\bar\\mu=1.2\\cdot80\\cdot\\tfrac1{30}=3.2/\\text{day},\\;\\;\\theta=\\tfrac1{730}\\\]

- Arrivals \\(A_t\\sim\\mathrm{Poisson}(\\lambda)\\), urgency \\(k\\sim(0.6,0.3,0.1)\\)
- One preferred home \\(n^\*\\sim\\pi=(.05,.10,.10,.75)\\), \\(g\_{pn^\*}\\sim U\\{60..90\\}\\), \\(g\_{pn}=0\\) otherwise
- Each occupied bed of home \\(n\\) frees w.p. \\(1-e^{-\\mu_n}\\) (no advance notice)
- Each waiting patient abandons w.p. \\(1-e^{-\\theta}\\); \\(w_p\\leftarrow w_p+1\\)

t=1: P=100 queued, w_p\~U{1..179}; c_n=5 of 20 beds per home

Symbolic · reward

### Utility \\(u\_{pn}\\) and immediate reward \\(R_t\\)

\\\[u\_{pn}=\\begin{cases} g\_{pn^\*}+0.1w_p+b_k+B\_{\\mathrm{pref}} & \\text{home}\\to n^\*\\ \\text{(permanent)}\\\\ 0.1w_p+b_k & \\text{home}\\to n\\neq n^\*\\ \\text{(temporary)}\\\\ -c_k & \\text{keep waiting}\\\\ g\_{pn^\*}+B\_{\\mathrm{pref}}-K\_{\\mathrm{temp}} & \\text{temporary}\\to n^\*\\\\ -c\_{\\mathrm{temp}} & \\text{stay temporary}\\\\ 0 & \\text{stay permanent} \\end{cases}\\\]

\\\[R_t(x)=\\sum_p\\sum_n u\_{pn}\\,x\_{pn}\\\]

b_k=(0,30,80) · c_k=(1,3,10)/day · B_pref=40 · K_temp=10 · c_temp=2

Symbolic · mask

### Masking layer \\(M\_{pn}(t)\\)

\\\[M\_{pn}=\\begin{cases} 0 & n\\neq0,\\ n\\neq l_p,\\ \\tilde c_n\\le0\\ \\text{(capacity)}\\\\ 0 & l_p\\neq0,\\ n=0\\ \\text{(no return home)}\\\\ 0 & l_p\\notin\\{0,n^\*\\},\\ n\\notin\\{l_p,n^\*\\}\\ \\text{(no temp}\\to\\text{temp)}\\\\ 0 & l_p=n^\*,\\ n\\neq l_p\\ \\text{(permanent is final)}\\\\ 1 & \\text{otherwise} \\end{cases}\\\]

\\\[\\tilde c_n=c_n(t)-\\textstyle\\sum\_{q\\prec p}\\mathbf 1\[a_q=n,\\ l_q\\neq n\]\\;\\Rightarrow\\;\\sum_p x\_{pn}\\le c_n(t)\\\]

Residual capacity \\(\\tilde c_n\\) is updated patient by patient in the order temporary → waiting (urgency, wait) → permanent.

## 1 · Training pipeline

Stage A imitates the BIP to give the actor a sensible start; stage B improves it with PPO on 14-day rollouts of the continuing waiting-list process. Output: the policy file `nesy_policy.pt`.

Stage A · behaviour cloning — 300 rollouts × 14 days, then 30 epochs

Environment

A1

### Varied start state

\\\[W\\sim U\\{0,\\dots,7\\},\\quad s_0=\\text{state after }W\\text{ BIP days}\\\]

Warm-up days create later-day situations (temporary residents, shorter queues), so the actor does not only see day 1.

Solver

A2

### BIP teacher plan

\\\[x^{\\mathrm{BIP}}=\\arg\\max\_{x\\in\\{0,1\\}}\\sum\_{p,n}u\_{pn}x\_{pn}\\\]

\\\[\\text{s.t. }\\sum_n x\_{pn}=1,\\ \\sum\_{p:\\,l_p\\neq n}x\_{pn}\\le c_n(t),\\ x\_{pn}\\le M\_{pn}\\\]

Myopic MILP on today's snapshot (SciPy `milp`).

Neural

A3

### Imitation loss

\\\[\\mathcal L\_{\\mathrm{BC}}=-\\frac1{|\\mathcal D|}\\sum\_{(s,a)\\in\\mathcal D}\\sum_p\\log\\pi\_\\phi\\!\\left(a^{\\mathrm{BIP}}\_p\\mid s,M_p\\right)\\\]

Adam lr 1e-3 · batch 64 · actor only

Output: initial actor weights \\(\\phi_0\\)

φ₀

Stage B · PPO — 500 updates; each update collects 8 rollouts × 14 days (B1–B4 every day)

Neural input

B1

### State encoding \\(s_t\\)

\\\[z_p=\\big\[\\mathbf 1\_{\\mathrm{wait}},\\mathbf 1\_{\\mathrm{placed}},\\mathbf 1\_{\\mathrm{temp}},\\tfrac{w_p}{365},\\mathrm{oh}(k_p),\\tfrac{g\_{p\\cdot}}{100},\\mathrm{oh}(n^\*\_p),\\mathrm{oh}(l_p)\\big\]\\\]

\\\[h_n=\\big\[c_n,\\ \\mathbb E D_n(1),\\ \\mathbb E C_n(7),\\ 7\\lambda\\pi_n,\\ \\mathrm{LOS}\_n\\big\]\\\]

\\\[\\mathbb E D_n(d)=o_n\\big(1-e^{-d\\mu_n}\\big),\\quad \\mathbb E C_n(7)=c_n+\\mathbb E D_n(7)\\\]

Expected discharges and arrivals come only from the rates μₙ and λ. No "days left" feature.

Neural

B2

### Pair-scoring actor–critic

\\\[e_p=\\phi(z_p),\\quad \\eta_n=\\psi(h_n)\\\]

\\\[\\ell\_{pn}=f\\big(e_p,\\eta_n,g\_{pn},\\mathbf 1\[n=n^\*\_p\],\\mathbf 1\[n=l_p\]\\big),\\quad \\ell\_{p0}=w^\\top e_p\\\]

\\\[V(s)=\\mathrm{MLP}\\big(\\mathrm{mean}\_p\\,e^{c}\_p,\\ \\tfrac1P\\textstyle\\sum_p e^{c}\_p,\\ h,\\ \\text{glob}\\big)\\\]

One shared network scores every (patient, home) pair; the critic has its own patient encoder \\(e^c_p\\).

Symbolic decoding

B3

### Masked sequential policy

\\\[\\pi\_\\phi(a\\mid s)=\\prod\_{p}\\mathrm{softmax}\\big(\\ell_p+\\log M_p\\big)\_{a_p}\\\]

Patients decided one at a time; the mask \\(M_p\\) uses the residual capacity left by earlier patients. Training samples \\(a_p\\); testing takes the arg max.

a_t

Environment

B4

### Execute day and reward

\\\[r_t=R_t(a_t)=\\sum_p u\_{p\\,a_p},\\qquad s\_{t+1}\\sim P(\\cdot\\mid s_t,a_t)\\\]

Admissions and transfers applied, then one day of arrivals, discharges and abandonments (shared model).

Neural · critic

B5

### GAE with value bootstrap

\\\[\\delta_t=\\tfrac{r_t}{10^4}+\\gamma V(s\_{t+1})-V(s_t),\\quad V(s\_{14})\\ \\text{estimated, not }0\\\]

\\\[\\hat A_t=\\sum\_{l\\ge0}(\\gamma\\lambda\_{\\mathrm{GAE}})^l\\delta\_{t+l},\\qquad \\hat R_t=\\hat A_t+V(s_t)\\\]

Day 14 is a truncation, not the end of the world: the waiting list continues.

γ=0.99 · λ_GAE=0.95

Optimiser

B6

### PPO update

\\\[\\rho_t=\\frac{\\pi\_\\phi(a_t\\mid s_t)}{\\pi\_{\\phi\_{\\mathrm{old}}}(a_t\\mid s_t)}\\\]

\\\[\\mathcal L=-\\mathbb E\\big\[\\min(\\rho_t\\hat A_t,\\ \\mathrm{clip}(\\rho_t,1\\pm\\epsilon)\\hat A_t)\\big\]+\\tfrac12\\mathbb E\\big\[(V(s_t)-\\hat R_t)^2\\big\]-\\beta\\,\\mathbb E\[\\mathcal H(\\pi\_\\phi)\]\\\]

ε=0.2 · β=0.01 · 4 epochs · Adam lr 1e-4 · grad-norm 0.5

↺ next update (fresh rollout seeds)

every 50 updates

Evaluation

B7

### Validation and checkpoint

\\\[\\bar G(\\phi)=\\frac18\\sum\_{j=1}^{8}\\sum\_{t=1}^{14}R_t\\big(\\arg\\max\\pi\_\\phi\\big),\\qquad \\phi^\\star=\\arg\\max\_{\\text{checkpoints}}\\bar G(\\phi)\\\]

Greedy policy scored on 8 held-out worlds (compared with BIP on the same worlds). **Output: \\(\\phi^\\star\\) saved to `nesy_policy.pt`**

## 2 · Testing pipeline

BIP_technique and NeSy_RL run side by side on the same world. Every day NeSy_RL looks 7 days ahead, executes only today's decisions and re-plans tomorrow: the 7-day window rolls forward and is not an episode end.

Environment

T1

### Load policy and fix the world

\\\[\\phi^\\star\\leftarrow\\texttt{nesy\\\_policy.pt},\\qquad \\xi_t=\\big(A_t,\\,U^{\\mathrm{dep}}\_t,\\,U^{\\mathrm{ab}}\_t\\big)\_{t=1}^{14}\\ \\text{shared by both methods}\\\]

Common random numbers: both methods face identical arrivals, discharge draws and abandonment draws, so differences come from decisions only.

For each day t = 1..14 — main.py: 1 world · evaluate.py: 20 worlds (seeds 700000+)

BIP_technique (myopic)

Solver

T2

### Snapshot BIP

\\\[x^{\\mathrm{BIP}}\_t=\\arg\\max_x\\sum\_{p,n}u\_{pn}x\_{pn}\\\]

\\\[\\text{s.t. }\\sum_n x\_{pn}=1,\\ \\sum\_{p:\\,l_p\\neq n}x\_{pn}\\le c_n(t),\\ x\\le M\\\]

Uses only the beds free right now; ignores expected discharges and arrivals.

NeSy_RL (7-day rolling lookahead)

Neural + symbolic

T3

### Candidate plans for today

\\\[\\mathcal X_t=\\big\\{x^{\\mathrm{BIP}}\_t,\\ \\arg\\max\\pi\_{\\phi^\\star},\\ x^{(1..6)}\\!\\sim\\pi\_{\\phi^\\star},\\ x^{\\mathrm{defer}},\\ x^{\\mathrm{reserve}}\\big\\}\\\]

\\\[\\text{defer: }\\hat d_p=\\frac{\\max(r_p+1-c\_{n^\*},0)}{o\_{n^\*}\\big(1-e^{-\\mu\_{n^\*}}\\big)},\\ \\ \\hat d_p\\le7\\ \\wedge\\ (c_k-0.1-c\_{\\mathrm{temp}})\\,\\hat d_p\\lt K\_{\\mathrm{temp}}\\\]

Deferral keeps a patient waiting when a bed at the preferred home is expected soon (\\(r_p\\) = place in that home's queue). Reserve forbids temporary beds for low/medium urgency today. Duplicate plans are dropped.

Environment model

T4

### Sample 16 futures from the rates

\\\[A\_{t+h}\\sim\\mathrm{Poisson}(\\lambda),\\ \\ n^\*\\sim\\pi,\\ \\ k\\sim(.6,.3,.1)\\\]

\\\[D\_{n,t+h}\\sim\\mathrm{Bin}\\big(o_n,\\,1-e^{-\\mu_n}\\big),\\ \\ \\text{abandon w.p. }1-e^{-\\theta},\\ \\ h=0..6\\\]

No discharge is known in advance and the true future is never used.

Rollout

T5

### Score each plan over 7 days

\\\[J_s(x)=R_t(x)+\\sum\_{h=1}^{6}\\gamma^h R\_{t+h}\\big(x^{\\mathrm{BIP}}\_{t+h}\\big),\\qquad \\bar J(x)=\\frac1{16}\\sum\_{s=1}^{16}J_s(x)\\\]

Plan \\(x\\) is applied today; BIP decides days 2–7 in each sampled future. All plans share the same 16 futures.

Symbolic guard

T6

### Robust selection

\\\[x^\\dagger=\\arg\\max\_{x\\in\\mathcal X_t}\\bar J(x),\\qquad \\Delta_s=J_s(x^\\dagger)-J_s(x^{\\mathrm{BIP}}\_t)\\\]

\\\[x^{\\mathrm{NeSy}}\_t=\\begin{cases}x^\\dagger & \\bar\\Delta\\gt z\\cdot\\mathrm{SE}(\\Delta),\\ z=1\\\\ x^{\\mathrm{BIP}}\_t & \\text{otherwise}\\end{cases}\\\]

x_t^BIP and x_t^NeSy (each on its own state)

Environment

T7

### Execute today only, advance one day

\\\[s^{\\pi}\_{t+1}=F\\big(s^{\\pi}\_t,\\ x^{\\pi}\_t,\\ \\xi_t\\big),\\qquad G^{\\pi}\\mathrel{+}=R_t\\big(x^{\\pi}\_t\\big),\\quad \\pi\\in\\{\\mathrm{BIP},\\mathrm{NeSy}\\}\\\]

Real arrivals, discharges and abandonments happen; tomorrow NeSy_RL plans the next 7 days again from the new state.

↺ t ← t + 1 (re-plan)

Output · main.py

T8a

### Comparison log

- `COMPARISON LOG: DAY t` only on days where the allocations differ
- Move types: Home→NH (permanent), Home→NH (temporary), NH→NH (temporary→permanent)
- Summary of days where NeSy_RL chose a different plan, with the changed patients
- 14-day totals: utility, admissions, transfers, waiting cost

Output · evaluate.py

T8b

### Paired comparison over 20 worlds

\\\[\\Delta\_\\omega=G^{\\mathrm{NeSy}}(\\omega)-G^{\\mathrm{BIP}}(\\omega),\\qquad \\bar\\Delta\\pm t\_{0.975,\\,19}\\,\\frac{s\_\\Delta}{\\sqrt{20}}\\\]

Paired t-test on \\(\\Delta\_\\omega\\) and win count. NeSy_greedy (actor only, \\(\\arg\\max\\pi\_{\\phi^\\star}\\), no lookahead) is reported as an ablation.