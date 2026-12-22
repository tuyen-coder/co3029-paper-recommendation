import numpy as np
import torch
from sentence_transformers import SentenceTransformer

torch.set_num_threads(4)
anchors = """Answer set programming and stable model semantics
Logic programming, nonmonotonic reasoning, Prolog and ASP
Inductive logic programming and relational machine learning
Knowledge representation and commonsense reasoning
Artificial intelligence and automated reasoning
Explainable artificial intelligence and interpretable machine learning
Explanations, justification and causal reasoning
Applications of AI to real world problems
Graph algorithms on networks and graph theory
Deep neural networks and machine learning
Training and verification of neural networks
Learning from data and prediction
Data mining, pattern discovery and classification
Reinforcement learning and decision making
Natural language processing and language models
Neuro-symbolic AI and probabilistic logic programming
Probability and probabilistic reasoning under uncertainty
Bayesian inference and statistical learning
Randomized algorithms and stochastic models
Markov chains and decision processes
Computational logic, logical reasoning and formal semantics
Modal logic and temporal logics
Description logics, ontologies and semantic web
Knowledge graphs and knowledge bases
Causal models and counterfactual explanations
Automated planning, search and scheduling
Multi-agent systems and epistemic reasoning
Belief change, revision and reasoning with preferences
Argumentation frameworks and their semantics
Constraint solving and optimization
Biomedical applications and clinical decision support
Autonomous vehicles, self driving cars, road traffic and intelligent transportation
Computer vision and object detection
Robotics, control and intelligent systems
Cryptography, encryption and information security
Network protocols and wireless communication
Quantum computing and quantum information
Mathematical logic and proof theory
Semantics of programming languages
Concurrency and process calculi
Algebra, topology and category theory
Type theory and lambda calculus
Automata, formal languages and games
Program synthesis and model checking
Software verification, static analysis and debugging
Hardware verification and computer architecture
Program correctness, termination and invariants
Runtime verification tools and software libraries
Computational complexity and tractability
Abstract mathematical theory, foundations and proofs
Database systems, queries and data integration
Proceedings of an international conference or workshop""".splitlines()
model = SentenceTransformer("bge", device="cpu", local_files_only=True)
np.save("anchors.npy", model.encode(anchors, normalize_embeddings=True))
