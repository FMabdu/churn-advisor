# AI Usage Report – Member 4 (AI Models: Classification, Clustering, Recommender)

**Tool used:** Claude (Anthropic)

## Prompts (summary)
- Shared the project guidelines and our project idea, and asked Claude to explain the project, and the deliverables.
- Asked Claude to explain my part (AI models) step by step and to write first versions of `classification.py`, `clustering.py` and `recommender.py`.
- Asked follow-up questions about code and concepts I did not understand: logging, decision thresholds, class weights, encoding and scaling, data leakage, and choosing k.

## How AI was used
- **Understanding my role:** Claude explained the difference between classification and clustering, the evaluation metrics, and how my modules connect to the rest of the project.
- **Code drafts:** Claude generated first versions of `src/classification.py`, `src/clustering.py`, `src/recommender.py, and `tests/test_models.py`. 
- **Troubleshooting:** Claude helped me understand and fix errors I got while running `pytest` and while moving my files into the shared repository.

## Verification and corrections
- Ran `pytest` locally: 53 tests pass (my model tests and the other members' tests).
- A test I ran showed that the first order of the recommender rules gave almost every high-risk customer the same offer (2,355 of 2,391). We changed the rule order and the test now passes.
- Changed the high-risk threshold from 0.60 to 0.70 after checking what share of customers it flagged (34% with 0.60).

## What I did independently
Set up the environment and ran all the code and tests, ran the experiments on the real dataset and read the results, chose the number of clusters (k = 4) from the elbow and silhouette results, adjusted the risk thresholds, created my Git branch and pull request, adapted my modules to the team's conventions, and wrote my report section and slides from the results. I am responsible for explaining my modules, my metrics and my results in the demonstration.