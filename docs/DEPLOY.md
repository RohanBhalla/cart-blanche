# Deploying the public demo

The public demo is the Streamlit page (`demo/app.py`) in **saved-answers-only mode** (`CARTBLANCHE_SAVED_ONLY=1`):
it replays the model answers our runs already saved and never calls a model. The server holds no API key, and
visitors can't spend anyone's credit. A request or version nobody has run yet shows "No saved answer". The default
request and attack always work.

It runs on [Render](https://render.com)'s free plan (512 MB of memory) from an image on GitHub's registry
(ghcr.io). The image has no PyTorch, which keeps it at about 350 MB of memory: every vector the replays need is
saved in `cache/embeddings` first.

The store, the photo list and the saved answers are not in git, so the image is built on a machine that has them:

- `data/cartblanche.sqlite` (the store, about 1.4 GB; `python -m cartblanche.env.build_db`)
- `data/images.json` (the product photos; `python -m cartblanche.env.images`)
- `cache/llm` and `cache/embeddings` (the saved answers, filled by our runs)

`.dockerignore` lets only these, the code, the configs and the tasks into the image. `.env` never goes in.

## Build and push the image

```bash
python -m cartblanche.eval.public_demo        # saves the vectors and rankings the replays need (no API calls)
docker build --platform linux/amd64 -t ghcr.io/<your-github-user>/cartblanche-demo:latest .
gh auth refresh -h github.com -s write:packages                       # once: lets the GitHub CLI push images
gh auth token | docker login ghcr.io -u <your-github-user> --password-stdin
docker push ghcr.io/<your-github-user>/cartblanche-demo:latest
```

The first time, make the package public so Render can pull it without a password: on GitHub, your profile,
Packages, `cartblanche-demo`, Package settings, Change visibility, Public. The image holds only the public Amazon
dataset, our code and saved answers, no keys.

## Create the Render service (once)

Render dashboard: New, Web Service, Existing image, `ghcr.io/<your-github-user>/cartblanche-demo:latest`,
instance type **Free**, then Create. Render sets `$PORT` and the image listens on it. The page is at the
`onrender.com` address Render shows.

The free plan sleeps after 15 minutes without visitors; the next visit wakes it in about a minute.

## Later deploys

After new runs (more saved answers) or a demo change: run the build-and-push block again, then on Render press
Manual Deploy, Deploy latest reference.

## Try the image locally first

```bash
docker run --rm -m 512m -p 8090:10000 ghcr.io/<your-github-user>/cartblanche-demo:latest   # open http://localhost:8090
```

`-m 512m` gives it the free plan's memory, so a page that would run out of memory there fails here too.
