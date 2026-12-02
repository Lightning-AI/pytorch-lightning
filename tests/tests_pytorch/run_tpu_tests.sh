set -e  # exit on error

echo "--- Install packages ---"
# show what's already installed
pip3 list
# typing-extensions==4.5.0 comes pre-installed in the environment, and pydantic doesn't support that, however,
# pip cannot upgrade it because it's in the system folder: needs sudo
sudo pip3 install -U typing-extensions
# set particular PyTorch version
pip3 install -q wget packaging
python3 -m wget https://raw.githubusercontent.com/Lightning-AI/utilities/main/scripts/adjust-torch-versions.py
for fpath in `ls requirements/**/*.txt`; do
  python3 adjust-torch-versions.py $fpath {PYTORCH_VERSION};
done
pip3 install torch_tpu
pip3 install .[pytorch-extra,pytorch-test] pytest-timeout
pip3 list

echo "--- Sanity check TPU availability ---"
python3 -c "import torch, torch_tpu; print(torch_tpu, torch.accelerator.current_accelerator())"
python3 -c "from lightning.pytorch.accelerators import TorchTPUAccelerator; assert TorchTPUAccelerator.is_available()"
echo "Sanity check passed!"

echo "--- Running PL tests ---"
cd tests/tests_pytorch
PL_RUN_TPU_TESTS=1 python3 -m coverage run --source=lightning -m pytest -vv --durations=0 --timeout 60 ./

echo "--- Running standalone PL tests ---"
PL_RUN_TPU_TESTS=1 PL_STANDALONE_TESTS_BATCH_SIZE=1 bash ../run_standalone_tests.sh "."

echo "--- Generating coverage ---"
python3 -m coverage xml
mv coverage.xml ~
