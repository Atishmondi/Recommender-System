# News Article Recommender System

A hybrid recommender that suggests articles by combining what an article is about (content-based) with what similar readers engaged with (collaborative filtering).

## Dataset

Articles shared on an internal company news platform, plus how users interacted with them:

- `shared_articles.csv`: 3,122 articles with title, text and metadata
- `users_interactions.csv`: 72,312 interactions from 1,895 users across 2,987 articles

## Approach

**1. Implicit ratings.** Each interaction type is weighted by how strong a signal it is:

| Event | Weight |
|---|---|
| View | 1.0 |
| Like | 2.0 |
| Bookmark | 2.5 |
| Follow | 3.0 |
| Comment | 4.0 |

**2. Content-based.** The article text is vectorised with TF-IDF (English stop words removed). The 10 articles most similar to a given article by cosine similarity are returned.

**3. Collaborative filtering.** A user × article rating matrix is factorised with truncated SVD. Each user is scored against all articles in the latent space, and the top 5 are returned.

**4. Hybrid.** The union of both lists, so a user sees articles like the one they're reading as well as articles that readers like them engaged with.

## Example

For a reader of *"Why Decentralized Conglomerates Will Scale Better than Bitcoin"*, the system recommends related pieces such as:

- Confused by blockchains? Revolution vs Evolution
- Ethereum and Bitcoin Are Market Leaders But Not Competitors
- Are you a bitcoin denialist?

## Run it

```bash
pip install pandas numpy scikit-learn scipy
jupyter notebook news_article_recommendation_system.ipynb
```

The datasets are included in the repo, so the notebook runs as is.

## Possible next steps

- Evaluate offline with precision@k on held-out interactions
- Rank the hybrid list by a blended score rather than a plain union
- Tune the number of SVD components (currently 2)
