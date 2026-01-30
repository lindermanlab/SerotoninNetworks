conda create -n prediction_fos
conda activate prediction_fos
conda install pytorch torchvision torchaudio cudatoolkit=11.0 -c pytorch
python fos_prediction.py
