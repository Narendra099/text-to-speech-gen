import os
import argparse
from trainer import Trainer, TrainerArgs
from TTS.tts.configs.shared_configs import BaseDatasetConfig
from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.datasets import load_tts_samples
from TTS.tts.models.vits import Vits, VitsAudioConfig
from TTS.config.shared_configs import BaseAudioConfig

def get_args():
    parser = argparse.ArgumentParser(description="Fine-tune VITS on custom dataset.")
    parser.add_argument("--dataset_path", type=str, default="data/custom_voice", help="Path to LJSpeech formatted dataset")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--output_path", type=str, default="models/trained_models", help="Output path for checkpoints")
    return parser.parse_args()

def main():
    args = get_args()
    
    print(f"Starting Fine-Tuning Setup for data at {args.dataset_path}")
    
    # 1. Define Dataset Config
    # Assuming LJSpeech format: metadata.csv with id|transcript|normalized_transcript
    dataset_config = BaseDatasetConfig(
        formatter="ljspeech", 
        meta_file_train="metadata.csv", 
        path=args.dataset_path
    )
    
    # 2. Define Audio Config
    audio_config = VitsAudioConfig(
        sample_rate=22050, 
        win_length=1024, 
        hop_length=256, 
        num_mels=80, 
        mel_fmin=0, 
        mel_fmax=None
    )
    
    # 3. Define the Model Configuration
    config = VitsConfig(
        audio=audio_config,
        run_name="vits_custom_voice",
        batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        batch_group_size=5,
        num_loader_workers=4,
        num_eval_loader_workers=4,
        run_eval=True,
        test_delay_epochs=-1,
        epochs=args.epochs,
        text_cleaner="english_cleaners",
        use_phonemes=True,
        phoneme_language="en-us",
        phoneme_cache_path=os.path.join(args.output_path, "phoneme_cache"),
        compute_input_seq_cache=True,
        print_step=25,
        print_eval=True,
        mixed_precision=True,
        output_path=args.output_path,
        datasets=[dataset_config],
        cudnn_benchmark=False,
    )
    
    # 4. Init audio processor
    # handled automatically in newer TTS versions by the model init
    
    # 5. Load Dataset Samples
    train_samples, eval_samples = load_tts_samples(
        dataset_config,
        eval_split=True,
        eval_split_max_size=config.eval_split_max_size,
        eval_split_size=config.eval_split_size,
    )
    
    print(f"Loaded {len(train_samples)} training samples and {len(eval_samples)} evaluation samples.")
    
    # 6. Init the model
    # To start from scratch, instantiate directly. To finetune, set `restore_path` in TrainerArgs if known.
    model = Vits(config)
    
    # 7. Initialize Trainer
    trainer = Trainer(
        TrainerArgs(),
        config,
        args.output_path,
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples,
    )
    
    # 8. Run Training
    print("Launching Training...")
    try:
        trainer.fit()
    except Exception as e:
        print(f"Training aborted or failed: {e}")

if __name__ == "__main__":
    main()
