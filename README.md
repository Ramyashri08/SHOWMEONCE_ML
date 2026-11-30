# ShowMeOnce

Few-shot image recognition. A pretrained CLIP image encoder turns images into embeddings. To teach a new class you upload 3-5 photos and their embeddings are averaged into a class prototype. A query image gets the class whose prototype has the highest cosine similarity, or "unknown" if the best similarity is below a threshold. No retraining is needed.

The prototype method is benchmarked on CIFAR-100 against a resnet18 fine-tuned on the same few examples.

## How to run

Install and run the experiments (a free Colab GPU is enough), from inside the showmeonce folder:

```
pip install -r requirements.txt
python benchmark.py
python ablations.py
```

Then start the dashboard (works on a laptop CPU, copy the results folder over if you ran the experiments on Colab):

```
streamlit run app.py
```

Settings such as the unknown threshold are in config.yaml.

## Results

Placeholder: fill in after running benchmark.py and ablations.py.

| examples per class | CLIP prototype | fine-tuned resnet18 |
|---|---|---|
| 1 | | |
| 3 | | |
| 5 | | |
| 10 | | |
| 50 | | |
