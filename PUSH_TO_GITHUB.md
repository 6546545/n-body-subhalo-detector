# Push this project to a new GitHub repo

The project is already committed on branch `main`. To push to a **new** GitHub repository:

## 1. Create the repo on GitHub

- Open **https://github.com/new**
- **Repository name:** e.g. `n-body-subhalo-detector` (or any name you prefer)
- Leave it **empty** (no README, no .gitignore, no license)
- Click **Create repository**

## 2. Add the remote and push

In this directory, run (replace `YOUR_USERNAME` and `YOUR_REPO` with your GitHub username and repo name):

```bash
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

Example if your username is `jane` and the repo is `n-body-subhalo-detector`:

```bash
git remote add origin https://github.com/jane/n-body-subhalo-detector.git
git push -u origin main
```

If you use SSH:

```bash
git remote add origin git@github.com:YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

After this, your code will be on GitHub and you can remove this file if you like.
