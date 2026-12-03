# Deploying the public demo

The public demo is the Streamlit page (`demo/app.py`) in **saved-answers-only mode**: it replays the model answers
our runs already saved and never calls a model. So the server holds no API key, and visitors can't spend anyone's
credit. A request or version nobody has run yet shows "No saved answer". The default request and attack always work.

It runs on [Fly.io](https://fly.io), built from your own project folder. The store, the photo list and the saved
answers are not in git, so the image has to be built on a machine that has them:

- `data/cartblanche.sqlite` (the store, about 1.4 GB; `python -m cartblanche.env.build_db`)
- `data/images.json` (the product photos; `python -m cartblanche.env.images`)
- `cache/llm` and `cache/embeddings` (the saved answers, filled by our runs)

`.dockerignore` lets only these, the code, the configs and the tasks into the image. `.env` never goes in.

## First deploy

```bash
brew install flyctl
fly auth signup            # or: fly auth login
fly launch --no-deploy --copy-config --name <a-free-app-name>   # keeps our fly.toml, picks a free name
fly deploy                 # builds the image from this folder and uploads it (about 2-3 GB, a few minutes)
fly open
```

## Later deploys

After new runs (more saved answers) or a demo change: `fly deploy` from the project folder.

## Cost

One shared CPU with 2 GB of memory. The machine stops when nobody is using it and starts on the next visit (the
first page load then takes about 20 seconds), so you pay mostly for the time it runs, plus a little for the stored
image. Check the current prices on fly.io.

## Try the image locally first

```bash
docker build --platform linux/amd64 -t cartblanche-demo .
docker run --rm -p 8090:8080 cartblanche-demo     # then open http://localhost:8090
```
