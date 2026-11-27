# download to the data folder
mkdir -p data
cd data
wget https://www.openslr.org/resources/104/Hindi-English_train.tar.gz
wget https://www.openslr.org/resources/104/Hindi-English_test.tar.gz
wget https://www.openslr.org/resources/104/subtask2_blindtest_wReadme.tar.gz

# untar the files
tar -xzf Hindi-English_train.tar.gz
tar -xzf Hindi-English_test.tar.gz
tar -xzf subtask2_blindtest_wReadme.tar.gz

# make a processed folder with train, test and blindtest
mkdir -p processed
cd processed
mkdir -p train
mkdir -p test
mkdir -p blindtest