# Putting the study pages on Vercel through GitHub (Hobby plan)

The folder `vercel_site/` is a finished static site and is ready to be pushed as a Git repository as it is:

| File | What it is |
|---|---|
| `index.html` | home page with links to the four documents |
| `study-guide.html` | the technical study guide |
| `wing-mesh-examples.html` | the public wing and mesh examples |
| `questions-mesh-ml.html`, `questions-mlops-fastapi.html` | the two question banks |
| `vercel.json` | tells Vercel: no framework, no build step, short addresses, "do not index" header |
| `robots.txt` | asks search engines not to list the pages |
| `.gitignore`, `.vercelignore`, `README.md` | small housekeeping files for the repository |

There is nothing to install or build. Every page works on a phone, and dark mode follows the device.

Two settings matter more than everything else on this page, because the pages say which company you are
interviewing with and describe your current work:

1. the GitHub repository is **private** (Step 1), and
2. the Vercel site asks for a **login** (Step 4).

A public repository can be read by anyone, whatever Vercel is set to. A private repository with an unprotected
Vercel address can still be read by anyone who has the address. You need both.

## Step 1. Create a private repository on GitHub

1. On GitHub choose **New repository**.
2. **Owner: your personal account**, not an organisation. Vercel's Hobby plan deploys private repositories from
   a personal account; a private repository that belongs to a GitHub organisation needs a paid plan.
3. Give it a neutral name, for example `study-notes`.
4. Set visibility to **Private**.
5. Do not add a README, a `.gitignore` or a licence (the folder already has what it needs). Create the repository.

## Step 2. Put the files into it (choose one way)

**A. From a terminal**

```bash
cd vercel_site
git init -b main
git add .
git commit -m "Study notes site"
git remote add origin https://github.com/<your-username>/study-notes.git
git push -u origin main
```

If you use the GitHub CLI, Steps 1 and 2 are one command, run inside `vercel_site/`, after `git init -b main`,
`git add .` and `git commit`:

```bash
gh repo create study-notes --private --source=. --push
```

**B. In the browser**

On the page of the new, empty repository choose **uploading an existing file**, drag in the *contents* of
`vercel_site/` (the files themselves, not the folder), and commit. The files must sit at the top level of the
repository, so that `index.html` and `vercel.json` are not inside a sub-folder. The two files whose names start
with a dot may be hidden by your file manager; the site works without them.

**Check before going on:** open the repository page in a private browser window. GitHub must show a "not found"
page. If you can see the files without being signed in, the repository is public: change it under
**Settings → General → Danger Zone → Change repository visibility**.

## Step 3. Import the repository into Vercel

1. Sign in to Vercel with the same GitHub account.
2. Choose **Add New… → Project**, and under **Import Git Repository** pick the repository.
   If it is not in the list, follow the link that adjusts the GitHub App permissions and give Vercel access to
   **only this repository**.
3. On the configuration screen:
   - **Framework Preset:** Other
   - **Root Directory:** `./` (leave as it is)
   - **Build Command, Output Directory, Install Command:** leave the overrides switched off
   - no environment variables
4. Give the project a neutral name: it becomes part of the address, `<name>.vercel.app`.
5. Choose **Deploy**. With no build step this takes a few seconds.

The exact wording of buttons changes now and then; the three things that matter are "Other", root directory
unchanged, no build command.

## Step 4. Make the site private, straight away

A new deployment is public: anyone with the address can read it.

1. Open the project in the Vercel dashboard.
2. Open **Deployment Protection** (under **Settings**; newer dashboards list it under **Security**).
3. For **Vercel Authentication**, choose **All Deployments**, and save.

"All Deployments" protects the production address as well as the preview addresses. Vercel's documentation
states that it is available on all plans at no extra cost (changed in September 2026; older articles still say
that protecting production needs a paid plan).

4. **Check it:** open the address in a private browser window. It must ask for a Vercel login. If the page
   appears without a login, the setting did not take effect.

From then on, studying on another device means signing in to Vercel once on that device.

If you want the site private from the first second, look for a default Deployment Protection setting in your
account settings and set it to All Deployments before Step 3; the documentation describes such a default for
new projects.

## Updating the pages later

Every push to the `main` branch produces a new production deployment by itself. So:

```bash
# in the practice pack: rebuild the site folder after changing the sources
python scripts/build_vercel_site.py

# in your clone of the repository: copy the changed files in, then
git add .
git commit -m "Update notes"
git push
```

If your repository *is* the `vercel_site/` folder (way A above), the rebuild writes straight into it and the
three git commands are all you need. A push to any other branch creates a preview deployment with its own
address; with "All Deployments" those are protected too.

## If a deployment is blocked

For a private repository Vercel deploys a commit only when it can match the **author of the commit** to the
owner of the Hobby account. The usual cause of a "commit author did not have access" message is a commit made
with an e-mail address that GitHub does not know as yours. Fix:

```bash
git config user.email "<an e-mail address registered in your GitHub account>"
git commit --amend --reset-author --no-edit
git push --force-with-lease
```

Commits made in the GitHub web page (way B) always carry your GitHub identity, so they are not affected.

## Other ways to deploy, without GitHub

- **Vercel Drop:** open `vercel.com/drop` and drag the `vercel_site` folder onto the page.
- **Vercel CLI:** `npm i -g vercel`, then `vercel --prod` inside `vercel_site/`.

Step 4 applies to these in the same way.

## Notes

- The "do not index" signals in `vercel.json`, `robots.txt` and the pages only ask search engines not to list
  the pages. They are not access control. Steps 1 and 4 are.
- The Hobby plan is for personal, non-commercial use, which this is.
- I could not create the repository or deploy for you: both need your accounts. The site was tested with a local
  web server (all pages load, links work, no errors, phone width).
- Sources, read on 3 December 2026: Vercel documentation "Deploying Git Repositories with Vercel" (private
  repositories, commit author rule), "Troubleshoot project collaboration", "Configure a build" (the Other
  preset), "Deployment Protection" (All Deployments on all plans), and Vercel staff answers in the Vercel
  community on Hobby and private repositories.
