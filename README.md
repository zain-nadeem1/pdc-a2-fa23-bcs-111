# CSC334 Assignment 2

Muhammad Zain Nadeem · FA23-BCS-111 · Fall 2026

The repository trains a ResNet-50 on Kaggle T4 ×2, serves it through FastAPI and Docker, and uses a Jenkins Freestyle job to retrain and deploy only when the test accuracy improves.

| Required item | Value |
| --- | --- |
| GitHub repository | `pdc-a2-fa23-bcs-111` |
| Public Docker Hub repository | `fa23-bcs-111-food101` |
| Initial Docker tags | `latest` and `build-0` |
| Kaggle source | `dansbecker/food-101` |
| Personal split | 70,700 train, 20,200 test, 10,100 instructor-reserved |
| Model files | `model.pt`, `metrics.json` |
| PDF for CUI portal | `FA23-BCS-111.pdf`, up to 6 pages, at least 8 screenshots |

## 1. Prepare the repository and accounts

1. Extract the package. Work from the inner `pdc-a2-fa23-bcs-111` directory. The report template stays outside that directory.
2. On Kaggle, verify your phone number so the account can use GPUs and internet access. In Kaggle settings, generate an API token. Find your Kaggle username slug in your profile URL.
3. In `kaggle/kernel-metadata.json`, replace **all three** occurrences of `YOUR_KAGGLE_USERNAME` with that exact slug. Keep `dansbecker/food-101`, the two private dataset slugs and the T4 ×2 setting.
4. Create an empty GitHub repository named `pdc-a2-fa23-bcs-111`. A public repo simplifies anonymous verification and Jenkins checkout. A private repo also needs a GitHub checkout credential and access for the instructor. In repository **Settings → Collaborators**, invite `qasimalik@gmail.com` so the grader can push. Create a **public** Docker Hub repository named `fa23-bcs-111-food101` and a Docker Hub access token with read/write access.
5. From a Bash terminal on Linux, WSL, or the VM, commit the prepared files. Replace the GitHub username before running the push.

```bash
git init -b main
git add .
git commit -m "Add Food-101 training, serving, and Jenkins pipeline"
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/pdc-a2-fa23-bcs-111.git
git push -u origin main
```

Keep the supplied JSON at `config/FA23-BCS-111.json`. The repo uses the Appendix A split code verbatim. Commit only code, settings, and image IDs. The Food-101 image files stay on Kaggle, and checkpoints are excluded from Git.

## 2. Create the private Kaggle datasets and train the initial model

The following commands use the GNU `timeout` command and Python 3. On Windows, use WSL or the Linux VM. Run everything in the repository root.

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install kaggle==2.2.5 six==1.17.0
read -rsp 'Kaggle API token: ' KAGGLE_API_TOKEN; echo
export KAGGLE_API_TOKEN
kaggle kernels push --help

bash scripts/initial.sh setup
```

The two datasets created by setup are private by default.

| Private dataset | Initial contents |
| --- | --- |
| `fa23-bcs-111-food101-batches` | Run settings, your split config, and a byte-for-byte copy of Appendix A named `pdc-split.txt`. A copy of `train.py` supports Kaggle execution contexts where spawned workers need an importable file. |
| `fa23-bcs-111-food101-checkpoint` | A JSON marker. The initial model is added once training finishes. |

The script prints two account-specific `kaggle datasets status` commands. Run both and wait for `"status": "ready"`. If a dataset was created on a previous setup attempt, use its existing private resource and create only the missing one using the corresponding folder shown in `scripts/initial.sh`.

```bash
bash scripts/initial.sh train
```

This publishes the Kaggle script as `pdc-a2-fa23-bcs-111`. The metadata attaches Food-101, your private batch dataset, and your private checkpoint dataset. In [Kaggle Code](https://www.kaggle.com/code), open your script. Verify GPU T4 ×2, Internet On, and the three attached inputs. Open the version log and check that it reports two T4 devices and `train=70700 test=20200`. Keep the terminal session running until download finishes.

On Kaggle the script executes the exact Appendix A program with copy names suited to the dataset mount. If you need the literal command from the PDF for a manual check in Kaggle with the repository files present, use the Kaggle path that contains both `meta/` and `images/`:

```bash
python split.py config/FA23-BCS-111.json /kaggle/input/REPLACE_WITH_ACTUAL_FOOD101_ROOT .
```

The initial job first times one epoch on one T4 and one epoch on both T4s with the same split and global batch size. It starts a fresh ImageNet-pretrained ResNet-50 run for 16 epochs using PyTorch DDP and mixed precision, then scores all 20,200 held-out examples once. Accuracy is top-1 as a fraction. The first 16-epoch training duration excludes the two benchmark epochs and test evaluation. The timing summary also records the full train-and-test stage for a comparable first-run versus retrain figure.

After completion, the helper downloads `model.pt`, `metrics.json`, `run_summary.json`, `train.txt`, and `test.txt`. It puts the first two in `artifacts/` and the splits in `data/`. Retain the output directory under `.pdc-local/` for report evidence. Check baseline metrics before publishing:

- `student_id` is `FA23-BCS-111`, `model_version` is `build-0`, and `trained_on_batch` is `none`.
- `gpus` is 2 and `train_minutes` meets the 30–90 minute grading window.
- Full-test top-1 accuracy is at least 0.70. Use your actual measured results.

Then seed the private checkpoint, commit the personal ID lists, and push.

```bash
bash scripts/initial.sh checkpoint
git add data/train.txt data/test.txt
git commit -m "Add personal Food-101 train and test IDs"
git push
```

If you need to resume after a terminal disconnect, use `kaggle kernels status YOUR_KAGGLE_USERNAME/pdc-a2-fa23-bcs-111`. Once the initial run completes, download into a fresh directory with `kaggle kernels output YOUR_KAGGLE_USERNAME/pdc-a2-fa23-bcs-111 -p .pdc-local/recovered`. Copy `model.pt` and `metrics.json` from there into `artifacts/` and the two split files into `data/`. Keep `run_summary.json` with the downloaded output.

The CLI accelerator identifier is `NvidiaTeslaT4`. The notebook uses Kaggle's Script mode with `train.py` as required. [Kaggle kernel CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md) · [Kaggle kernel metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md)

## 3. Deploy the initial container

1. Use an Ubuntu x86-64 cloud VM with at least **4 GB RAM** for Docker and Jenkins together. The app alone needs at least **2 GB RAM**. Use a stable public VM address and enough disk space for Docker images and Jenkins. Set the cloud firewall/security group to allow the grader and GitHub webhook to reach ports **8000** and **8080**. Restrict SSH to your address.
2. Install Docker, Java 21, and Jenkins LTS. For Ubuntu 24.04 the shell prerequisites can be installed with the commands below. Follow Jenkins's current Ubuntu LTS installation steps, then start the service. [Jenkins Ubuntu LTS installation](https://www.jenkins.io/doc/book/installing/linux/) · [Docker Linux permissions](https://docs.docker.com/engine/install/linux-postinstall/)

```bash
sudo apt update
sudo apt install -y docker.io git curl python3 python3-venv fontconfig openjdk-21-jre
sudo systemctl enable --now docker
# Run after Jenkins is installed so that the jenkins account exists.
sudo usermod -aG docker "$USER"
sudo usermod -aG docker jenkins
sudo systemctl restart jenkins
```

Reconnect your SSH session after changing your Docker group. Verify both your login and the Jenkins service user can access Docker with `docker info` and `sudo -u jenkins docker info`. The Docker group can control the host. Keep Jenkins administration and build permissions limited to trusted accounts.

3. On the VM clone or pull the repo and place the **actual** baseline `model.pt` and `metrics.json` in its `artifacts/` directory. If you ran the Kaggle CLI elsewhere, transfer just these two files to the VM using `scp`. If you ran it on the VM, the helper already put them there. From this repo on the VM:

```bash
export DOCKERHUB_USERNAME=YOUR_DOCKERHUB_USERNAME
IMAGE="$DOCKERHUB_USERNAME/fa23-bcs-111-food101"
read -rsp 'Docker Hub token: ' PDC_DOCKER_TOKEN; echo
printf '%s\n' "$PDC_DOCKER_TOKEN" | docker login -u "$DOCKERHUB_USERNAME" --password-stdin
unset PDC_DOCKER_TOKEN

docker build -t "$IMAGE:build-0" -t "$IMAGE:latest" .
docker push "$IMAGE:build-0"
docker push "$IMAGE:latest"
docker run -d --restart always --name food101-fa23-bcs-111 -p 8000:8000 "$IMAGE:build-0"

curl -fsS http://127.0.0.1:8000/accuracy
```

4. From outside the VM, check that `http://YOUR_VM_PUBLIC_IP:8000/accuracy` returns all six metrics fields. Check `/docs` and use **POST /predict → Try it out** with a JPEG of food. It should return only `label` and `confidence`. To test via Bash:

```bash
curl -fsS -X POST -F 'image=@example.jpg' http://YOUR_VM_PUBLIC_IP:8000/predict
```

5. For the grader-style 200-image check, make a separate Kaggle notebook, enable internet, and attach `dansbecker/food-101`. In this notebook's **Add Input**, also attach the initial training script's Output so you can use its `test.txt` (or add that small ID list as your own private input). Paste `scripts/check_predictions.py` into a cell headed by `%%writefile /kaggle/working/check_predictions.py`. Then use a new cell, replacing the VM address and actual mounted test-list path:

```python
!python /kaggle/working/check_predictions.py http://YOUR_VM_PUBLIC_IP:8000 /kaggle/input/PATH_TO_INITIAL_OUTPUT/test.txt
```

The sample should score at least 0.65 and fall within 8 percentage points of `/accuracy`. Run this before submitting. Keep the received prediction responses and screenshots as evidence.

## 4. Configure the Jenkins Freestyle project

On the VM install the same Kaggle CLI in a virtual environment that the Jenkins service account can run:

```bash
sudo python3 -m venv /opt/pdc-kaggle
sudo /opt/pdc-kaggle/bin/python -m pip install kaggle==2.2.5 six==1.17.0
sudo -u jenkins /opt/pdc-kaggle/bin/python -m pip show kaggle
```

1. Visit `http://YOUR_VM_PUBLIC_IP:8080/` and finish the initial Jenkins setup. Install the **Git**, **GitHub**, and **Credentials Binding** plugins. Under **Manage Jenkins → Credentials → System → Global credentials → Add Credentials**, add **Secret text** entries `pdc-kaggle-token` and `pdc-dockerhub-token` with the actual tokens.
2. Create **New Item → Freestyle project** named `pdc-a2-fa23-bcs-111`. Under **Source Code Management → Git**, enter the GitHub clone URL and select branch `*/main`. If using a private repo, select a GitHub credential that can read it. Keep shallow clone and concurrent builds disabled.
3. Enable **GitHub hook trigger for GITScm polling**. On GitHub, open **Settings → Webhooks → Add webhook**. Set **Payload URL** to `http://YOUR_VM_PUBLIC_IP:8080/github-webhook/`, content type to `application/json`, and events to **Just the push event**. Keep the webhook active. Verify GitHub's recent delivery view shows a successful response. [Jenkins GitHub plugin](https://plugins.jenkins.io/github/)
4. In the job's **Build Environment**, select **Use secret text(s) or file(s)**. Bind the two credentials as secret text with variables `KAGGLE_API_TOKEN` and `DOCKERHUB_TOKEN`. Do not put token values in the Git repo, shell step, or screenshots.
5. Under **Build Steps → Execute shell**, paste these lines and substitute your Docker Hub username. Jenkins supplies `BUILD_NUMBER`. Keep `APP_PORT` aligned with the initial `docker run`.

```bash
#!/usr/bin/env bash
export PATH="/opt/pdc-kaggle/bin:$PATH"
export DOCKERHUB_USERNAME="YOUR_DOCKERHUB_USERNAME"
export APP_URL="http://127.0.0.1:8000"
export APP_PORT="8000"
bash scripts/jenkins.sh
```

6. Under **Manage Jenkins → Security → Authorization**, select **Logged-in users can do anything** and tick **Allow anonymous read access**, as the assignment requires. Save. In an incognito window, confirm the job and its console are readable at `http://YOUR_VM_PUBLIC_IP:8080/job/pdc-a2-fa23-bcs-111/`.
7. Save the job. Run **Build Now** once with the split-list commit checked out. It should say no new or modified batch and exit successfully.

### What happens for a batch push

1. The Jenkins job finds a new or modified `data/batch_*.csv` in `HEAD~1 → HEAD`. Push one batch per commit. It versions the private batch dataset and waits for a newer ready version.
2. Jenkins starts the script on T4 ×2, polls the specific Kaggle version for at most 40 minutes, and downloads that run's outputs. The script loads the accepted model and trains five epochs on the CSV's explicit labels plus 30,000 randomly sampled original training IDs. It keeps test IDs out of training. Your own smoke test uses only your original training split. The instructor's reserved IDs become eligible only when the grader provides them in a batch.
3. Jenkins compares the candidate fraction with the live app's fraction, using 0 if the app is unavailable. Equality counts as rejection. Rejection prints `model rejected` and exits successfully. The Docker registry, checkpoint, serving model and metrics stay at the current accepted version.
4. Improvement versions the private checkpoint, builds a new image, pushes `latest` and `build-BUILD_NUMBER`, replaces the container, and verifies its live metrics match the candidate. The job prints `model deployed` only after verification. The original `gpus` and `train_minutes` continue to describe the initial full training. On a container health failure the job attempts to restart the previous local image and fails the build. If failure occurred after an external write on the accepted branch, verify the checkpoint, both registry tags and live app agree before starting another batch.

## 5. Test the automatic loop with your own batch

Run from the GitHub repository after the initial ID lists have been committed and the public app is serving. Use `batch_smoke.csv` so the grader can add `batch_01.csv` later. This selects 100 IDs only from your original training split.

```bash
python3 - <<'PY'
import csv
import random
from pathlib import Path

ids = Path("data/train.txt").read_text().splitlines()
with Path("data/batch_smoke.csv").open("w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(["image_id", "label"])
    for image_id in random.Random(841652947).sample(ids, 100):
        writer.writerow([image_id, image_id.split("/")[0]])
PY

git add data/batch_smoke.csv
git commit -m "Test Jenkins webhook with a training-only batch"
git push
```

Before pushing record the public `/accuracy` JSON and Docker Hub `latest` digest. After pushing, confirm GitHub's webhook started a Jenkins build. Open its **Console Output** and keep the console text and URL. Use the retraining Kaggle log or the Jenkins `run_summary.json` printout for the retrain time. Record the app metrics and digest again.

| Build outcome | Verify after the build |
| --- | --- |
| `model deployed` | Improved accuracy, new `model_version`, `trained_on_batch: batch_smoke`, new `latest` digest, and corresponding versioned tag |
| `model rejected` | Same accuracy, model version, batch name and `latest` digest as before the push |

If a run fails, fix the issue shown in the build log, then retry the same batch intentionally. Leave `data/batch_01.csv` for the grader.

## 6. Complete and submit the report

Open the editable report template and replace every bracketed field with your measured values and actual service links. Replace the Kaggle owner placeholder in the printed metadata block with your committed metadata. Use your live console output and insert the indicated screenshots. Keep images within their boxes and verify the exported PDF page count.

| Required heading | Material to include |
| --- | --- |
| Architecture | The diagram, Kaggle inputs/T4 ×2 screenshot, and initial API metrics screenshot |
| Jenkins | Screenshots of SCM, trigger, credential bindings without secret values, and Execute shell. The versioned Jenkins shell code is in the template. |
| Dockerfile | Dockerfile, actual kernel metadata, and public Docker Hub tags/digest screenshot |
| Console log | Jenkins console output of one complete webhook-triggered run, its URL, a screenshot and the recorded decision |
| Speedup | First and retrain train-and-test time, one-GPU and two-GPU epoch times, their ratio, and the timing screenshots |

Use at least **8 real screenshots**. Save/export as **`FA23-BCS-111.pdf`**, at most **6 pages**, and upload it to the CUI portal. Fill the individual [submission form](https://forms.gle/n4GBNzmZHY3wXANq5) and verify your entry on the [response sheet](https://docs.google.com/spreadsheets/d/1uJ5VYrAShYkz3XfU9VbplmhnB7rB1Sw0GOCxqedxl3E/). Keep the app and Jenkins running until the instructor announces that grading is complete.
