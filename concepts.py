concepts = r"""
\bneural|deep|\bdnns?\b|\bcnn|perceptron|backprop|adversarial example
probabili
bayes|random|statisti|sampling|stochastic|markov|uncertain|monte carlo|distribution|entropy|gaussian
\basp\b|clingo|answer.set|stable model|\bxasp
logic program|programming|prolog|datalog|non.?monotonic|inductive logic
explain|explanat|interpretab|transparent|counterfactual|\bxai
machine learning|artificial intelligence|\bai\b|data mining|natural language|language model|\bllms?\b|\bnlp|neuro.symbolic
learn|training|trained|classification|prediction|recognition|detectio|dataset|clustering|data.driven|feature |estimation
\bgraphs?\b|\bnetworks?\b|\bnets?\b
\blogics?\b|logical
knowledge|reasoning|intelligence|ontolog|semantic web|expert system
\bmodels?\b|modelling|modeling
\bagents?\b|multiagent|epistemic|belief|preference|revision|planning|decision|strategic|coordination|schedul
vehicle|traffic|sensor|automotive|driv|autonom|cooperative|lidar|perception|pedestrian|aircraft|robot|motion|platoon
crypt|\bkey\b|protocol|secure|security|attack|blockchain|privacy|cipher|encryption|authentication|signature|ethereum|channel|communication|wireless|v2x|5g
health|medicine|medical|patient|clinical|biomed|hospital|diagnos|disease
\bquery|queries|querying|database|formula|datalog|horn|description logic|\bowl\b|entailment
argument|defeasible|acceptability|abstract framework
quantum|homotop|category|categorical|higher.order|lambda|λ|calculus|polymorph|monad|algebra|topolog|type theory
smt|\bsat\b|qbf|boolean|solver|bit.vector|linear arithmetic|interpolation|\bltl|\bctl|reactive
refinement|abstraction|static analysis|invariant|concurrent|concurrency|parallel|memory|runtime|termination|compiler|code|software|hardware
\btool|library|framework|platform|implementation|benchmark|synthesis|automata|automaton|timed|reachability
\bproof|theorem|prov|complexity|computation|computab|decidab|completeness|semantics
proceedings|conference|symposium|workshop|preface|foreword|invited talk|\bannual\b
""".strip().splitlines()
# Distinguish security terminology from argumentation and formal logic.
concepts[14] = (
    r"crypt|\bkey exchange|protocol|secure|security|cyberattack|side.channel|blockchain|privacy|cipher|encryption|authentication|digital signature|ethereum|communication|wireless|v2x|5g"
)
concepts[23] = r"proceedings|conference|symposium|workshop|preface|foreword|\bannual\b"
concepts += r"""
\basp\b|answer.set|stable model
deep|neural|perceptron
logics?\b|logic.based
graph|machine learning|neural network|knowledge base|language model
\bmarkov|bayes|probabili
medical|biomedical|health|medicine|clinical|patient
\bhybrid|\bmulti.agent|epistemic|\bagents?\b
causal|causation|causality|preference|belief
inductive|inference|relational|reasoning|constraints?
optimization|optimisation|optimal|minimal|minimi|approximation|bounds?
proofs?|theorem|sequent|deduction
equivalence|bisimulation|simulation|trace|equational|rewriting|refinement|soundness
definab|fragment|\bfo\b|temporal|fixpoint|first.order|modal|finite.variable
circuit|hardware|bit.vector|memory|cache|architecture|distributed|transaction|parallel|concurrent
geometric|geometry|topology|algebra|categor|monoid|monad|homotop|metric space
calculus|lambda|λ|type.system|type.theor|types|typed|linear type
formal verif|model checking|verifying|verified|verification
\btool\b|\bsolver|implementation|framework|platform|library|efficient|scalable|faster|benchmark
natural language|\bnlp|language model|\bllm|text |image|visual|data mining
""".strip().splitlines()
