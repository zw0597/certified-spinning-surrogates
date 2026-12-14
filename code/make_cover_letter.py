from docx import Document
from docx.shared import Pt
doc = Document()
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(12)
P = lambda t: doc.add_paragraph(t)
for line in ["Dr. Wei Zeng", "School of Physics and Mechanical and Electrical Engineering, Professor",
             "Longyan University, Longyan 364012, P.R. China", "E-mail: zengwei@lyun.edu.cn"]:
    P(line)
P("December 14, 2026")
for line in ["Prof. Carlos Guedes Soares", "Editor-in-Chief", "Reliability Engineering & System Safety"]:
    P(line)
P("Dear Professor Guedes Soares,")
P("We submit the manuscript entitled “Certified physics-consistent surrogates with distance-aware conformal error bounds for "
  "reliability-constrained process design: Application to multi-pass spinning” for consideration as a Research Paper in "
  "Reliability Engineering & System Safety.")
P("Surrogate models increasingly replace expensive simulations in process design and reliability analysis, and every such use ends "
  "in a decision: a design is accepted as feasible, a Monte Carlo sample is classified as safe, or an analysis is stopped. The "
  "reliability question behind each decision is how likely the surrogate is to cause a wrong acceptance, i.e. to declare a design "
  "safe whose true response violates a limit. Variance-based answers require a Gaussian-process model, carry no finite-sample "
  "guarantee and do not cover field-valued outputs that must obey exact physical laws. The manuscript treats the surrogate, its "
  "error bound and the resulting decision as one assurance chain: predictions are first made physically admissible, their errors "
  "are then certified with a distribution-free, distance-aware bound, and the bound finally controls the risk of accepting a design "
  "or a reliability classification. To our knowledge, this is the first framework that combines exact physical admissibility for "
  "arbitrary regressors with a finite-sample error certificate that requires only residuals and uses it to control the "
  "wrong-acceptance risk in both multi-objective process design and Monte Carlo reliability analysis.")
P("The main contributions are: (i) a convex admissible output set encoding exact volume conservation, unilateral tool contact and "
  "path monotonicity, together with an expressive neural reparameterisation and a closed-form projection that makes any regressor "
  "admissible, with an analytical bound on its effect on the error; (ii) a Lipschitz–conformal certificate with finite-sample "
  "coverage that widens away from the training data, needs no predictive variance and therefore applies to Gaussian processes, "
  "gradient-boosted trees, neural networks and field-level errors alike; (iii) certified trust regions with a bounded "
  "wrong-acceptance probability, a certify-or-simulate design loop in which every reported design is either certified or verified "
  "by simulation, and a certificate-based stopping rule for Monte Carlo reliability analysis; and (iv) a comprehensive evaluation on "
  "a path-dependent thermo-mechanical model of multi-pass spinning of poly-V pulleys with seven regressors, eleven interval methods "
  "including locally weighted conformal prediction, ablations, a design study, a reliability analysis against AK-MCS for three "
  "designs, regressors without a predictive variance, an independent axisymmetric finite element model of the same operation, and "
  "the four-branch, non-linear oscillator and borehole benchmarks, including rare-event variants with failure probabilities down to 1e-5. On the reference model the projection reduced the thickness error of every regressor by 10–77%, the "
  "certificate raised out-of-distribution coverage from 0.59–0.68 (split conformal) to 0.81–0.89, the design loop returned "
  "only feasible designs with 10% of the simulations of a simulation-based search, and the certificate-based stopping rule completed "
  "reliability analyses on a reusable surrogate without a single misclassified sample where the variance-based rule did not "
  "terminate; on the rare-event benchmarks it never stopped prematurely and misclassified at most one sample per run, at "
  "roughly twice the simulations of AK-MCS, whose variance-based rule occasionally missed the failure domain. On the finite element data, whose absolute predictions differ substantially from "
  "those of the reference model, the projection removed every envelope violation and the certificate kept its "
  "out-of-distribution advantage over split conformal prediction, showing that the framework transfers to mesh-based simulators "
  "with discretisation error. The study is simulation-based, and the manuscript states this explicitly. All code and data needed "
  "to reproduce the results are publicly available. We believe the topic fits the journal’s scope in "
  "reliability analysis, risk-informed decision making and the trustworthy use of data-driven models in engineering design.")
P("The manuscript has not been published and is not under consideration elsewhere. All authors have approved the submission.")
P("Thank you for your consideration.")
P("Sincerely,")
P("Wei Zeng")
doc.save("../submission/Cover_letter.docx")
open("../submission/cover_letter.txt", "w").write("\n".join(p.text for p in doc.paragraphs))
print("ok")
