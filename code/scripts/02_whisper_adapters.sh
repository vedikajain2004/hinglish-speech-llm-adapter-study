# python whisper_train.py --config ./configs/mucs--whisper-finentune-decoder_bottleneck_adapter.yaml
# ./scripts/clean_up.sh
# python whisper_inference.py --config ./configs/mucs--whisper-finentune-decoder_bottleneck_adapter.yaml


# python whisper_train.py --config ./configs/mucs--whisper-finentune-decoder_bottleneck_large_adapter.yaml
# ./scripts/clean_up.sh
# python whisper_inference.py --config ./configs/mucs--whisper-finentune-decoder_bottleneck_large_adapter.yaml

python whisper_train.py --config ./configs/mucs--whisper-finentune-encoder_bottleneck_adapter-decoder_bottleneck_adapter__hi.yaml
./scripts/clean_up.sh
python whisper_inference.py --config ./configs/mucs--whisper-finentune-encoder_bottleneck_adapter-decoder_bottleneck_adapter__hi.yaml