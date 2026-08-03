# Assignment 4 - Watermark Forging

## Setup

In the code directory run the following commands:
```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps trustmark>=0.9
```

The above commands are first create a virtual environment and activate that. then install the requirements for the project using `requirements.txt`. At the end we install trustmark using pip.

## Dataset layout

The Dataset layout must be like the following:

```text
Dataset/
  clean_targets/1.png ... 200.png
  watermarked_sources/WM_1/*.png ... WM_8/*.png   (25 same-message images each)
```

## Recreate the submission

To run `task_template.py` use the following command:

```bash
python task_template.py --dataset Dataset --out-dir outputs/forged --zip outputs/forged.zip
```

During execution, the script reports the processing status for each watermark group. It indicates whether a known watermarking scheme was identified or whether a watermark pattern was estimated using the black-box methods. For estimated groups, it also prints simple image quality statistics such as the average pixel change and PSNR.

The first run may take longer because some pretrained checkpoints are downloaded automatically and stored locally for future runs. Once all images are processed, the script creates `outputs/forged.zip`, which contains the required 200 PNG images ready for submission.

## Method

Our approach combines watermark scheme identification with black-box watermark estimation. For each watermark group, the script first checks whether the watermark matches a known public watermarking implementation. If a match is found, the hidden message is recovered and directly re-embedded into the corresponding target images. Otherwise, the watermark is estimated from the available source images.

### Known Watermark Scheme Identification

The script tests each watermark group against several public watermarking libraries. Candidate schemes are validated using message consistency across the source images and an encode-decode round-trip test. If a match is found, the recovered message is embedded into the target images using the original encoder.

### Black-Box Watermark Estimation

For unidentified groups, the watermark is estimated using two complementary methods: the averaging attack of Yang et al. and the watermark copy attack of Kutter et al. If no clear shared watermark pattern is detected, a preference-model estimator is used instead.

### Residual Embedding

The estimated watermark is added to the corresponding clean target images. The embedding strength is adjusted according to the estimated watermark signal to balance watermark detection performance and image quality.

## Leaderboard Submission

After generating `outputs/forged.zip`, update the API key in `submission.py` (or in `API_KEY.txt`) and make sure the submission path points to the generated ZIP file. Then submit it by running:

```bash
python submission.py
```

The script uploads the generated archive to the course leaderboard and prints the submission status.