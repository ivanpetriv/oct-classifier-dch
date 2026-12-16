python src/main.py --help
python src/main.py train-final \
    --config "config/svm/ldch-svm.yaml"
python src/main.py train-kfold \
    --config "config/svm/ldch-svm.yaml" \
    --n-splits 3
python src/main.py test \
    --config "config/svm/ldch-svm.yaml" \
    --output-image "artifacts/images/confusion_matrix.png"
python src/main.py inference \
    --config "config/svm/ldch-svm.yaml" \
    --image "dataset/test/DRUSEN/DRUSEN-1246453-18.jpeg"
python src/main.py tune \
    --config "config/svm/ldch-svm.yaml" \
    --n-trials 3 --n-splits 2
python src/main.py preprocess-dataset \
    --config "config/svm/ldch-svm.yaml" \
    --data "dataset/train" \
    --output "artifacts/preprocessed-2"
python src/main.py visualize-features \
    --config "config/svm/ldch-svm.yaml" \
    --image "dataset/test/CNV/CNV-1173253-15.jpeg" \
    --output-image "artifacts/images/features.png"
python src/main.py visualize-preprocessing \
    --config "config/svm/ldch-svm.yaml" \
    --image "dataset/test/CNV/CNV-1173253-15.jpeg" \
    --output-image "artifacts/images/preprocessing.png"
