export WANDB_API_KEY=

# CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$(pwd)" HF_HOME=../cache/huggingface/ ./train.sh

python -u train.py \
    --train_dir ../data/pca_formatted_data/UTS01/train \
    --val_dir ../data/pca_formatted_data/UTS01/val \
    --test_dir ../data/pca_formatted_data/UTS01/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 77 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 64 \
    --num_epochs 50 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --output_dir output/pca_UTS01_77_transcript \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name pca_UTS01_77_transcript \
    --sd_device cuda \
    --use_wandb


python -u train.py \
    --train_dir ../data/pca_formatted_data/UTS02/train \
    --val_dir ../data/pca_formatted_data/UTS02/val \
    --test_dir ../data/pca_formatted_data/UTS02/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 77 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 64 \
    --num_epochs 50 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --output_dir output/pca_UTS02_77_transcript \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name pca_UTS02_77_transcript \
    --sd_device cuda \
    --use_wandb

python -u train.py \
    --train_dir ../data/pca_formatted_data/UTS03/train \
    --val_dir ../data/pca_formatted_data/UTS03/val \
    --test_dir ../data/pca_formatted_data/UTS03/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 77 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 64 \
    --num_epochs 50 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --output_dir output/pca_UTS03_77_transcript \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name pca_UTS03_77_transcript \
    --sd_device cuda \
    --use_wandb










python -u train.py \
    --train_dir ../data/original_data/UTS01/train \
    --val_dir ../data/original_data/UTS01/val \
    --test_dir ../data/original_data/UTS01/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 77 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 32 \
    --num_epochs 50 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --output_dir output/bold_UTS01_77_transcript \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name bold_UTS01_77_transcript \
    --sd_device cuda \
    --use_wandb


python -u train.py \
    --train_dir ../data/original_data/UTS02/train \
    --val_dir ../data/original_data/UTS02/val \
    --test_dir ../data/original_data/UTS02/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 77 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 32 \
    --num_epochs 50 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --output_dir output/bold_UTS02_77_transcript \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name bold_UTS02_77_transcript \
    --sd_device cuda \
    --use_wandb

python -u train.py \
    --train_dir ../data/original_data/UTS03/train \
    --val_dir ../data/original_data/UTS03/val \
    --test_dir ../data/original_data/UTS03/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 77 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 32 \
    --num_epochs 50 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --output_dir output/bold_UTS03_77_transcript \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name bold_UTS03_77_transcript \
    --sd_device cuda \
    --use_wandb










python -u train.py \
    --train_dir ../data/pca_formatted_data/UTS01/train \
    --val_dir ../data/pca_formatted_data/UTS01/val \
    --test_dir ../data/pca_formatted_data/UTS01/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 10 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 64 \
    --num_epochs 30 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --output_dir output/pca_UTS01_10_transcript \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name pca_UTS01_10_transcript \
    --sd_device cuda \
    --use_wandb


python -u train.py \
    --train_dir ../data/pca_formatted_data/UTS02/train \
    --val_dir ../data/pca_formatted_data/UTS02/val \
    --test_dir ../data/pca_formatted_data/UTS02/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 10 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 64 \
    --num_epochs 30 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --output_dir output/pca_UTS02_10_transcript \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name pca_UTS02_10_transcript \
    --sd_device cuda \
    --use_wandb

python -u train.py \
    --train_dir ../data/pca_formatted_data/UTS03/train \
    --val_dir ../data/pca_formatted_data/UTS03/val \
    --test_dir ../data/pca_formatted_data/UTS03/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 10 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 64 \
    --num_epochs 30 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --output_dir output/pca_UTS03_10_transcript \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name pca_UTS03_10_transcript \
    --sd_device cuda \
    --use_wandb










python -u train.py \
    --train_dir ../data/original_data/UTS01/train \
    --val_dir ../data/original_data/UTS01/val \
    --test_dir ../data/original_data/UTS01/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 10 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 32 \
    --num_epochs 30 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --output_dir output/bold_UTS01_10_transcript \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name bold_UTS01_10_transcript \
    --sd_device cuda \
    --use_wandb


python -u train.py \
    --train_dir ../data/original_data/UTS02/train \
    --val_dir ../data/original_data/UTS02/val \
    --test_dir ../data/original_data/UTS02/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 10 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 32 \
    --num_epochs 30 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --output_dir output/bold_UTS02_10_transcript \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name bold_UTS02_10_transcript \
    --sd_device cuda \
    --use_wandb

python -u train.py \
    --train_dir ../data/original_data/UTS03/train \
    --val_dir ../data/original_data/UTS03/val \
    --test_dir ../data/original_data/UTS03/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 10 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 32 \
    --num_epochs 30 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --output_dir output/bold_UTS03_10_transcript \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name bold_UTS03_10_transcript \
    --sd_device cuda \
    --use_wandb











Start LLM rewriter

python -u train.py \
    --train_dir ../data/pca_formatted_data/UTS01/train \
    --val_dir ../data/pca_formatted_data/UTS01/val \
    --test_dir ../data/pca_formatted_data/UTS01/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 77 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 48 \
    --num_epochs 30 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --use_llm_rewriter \
    --output_dir output/pca_UTS01_77_caption \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name pca_UTS01_77_caption \
    --sd_device cuda \
    --use_wandb


python -u train.py \
    --train_dir ../data/pca_formatted_data/UTS02/train \
    --val_dir ../data/pca_formatted_data/UTS02/val \
    --test_dir ../data/pca_formatted_data/UTS02/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 77 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 48 \
    --num_epochs 30 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --use_llm_rewriter \
    --output_dir output/pca_UTS02_77_caption \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name pca_UTS02_77_caption \
    --sd_device cuda \
    --use_wandb

python -u train.py \
    --train_dir ../data/pca_formatted_data/UTS03/train \
    --val_dir ../data/pca_formatted_data/UTS03/val \
    --test_dir ../data/pca_formatted_data/UTS03/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 77 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 16 \
    --num_epochs 30 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --use_llm_rewriter \
    --output_dir output/pca_UTS03_77_caption \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name pca_UTS03_77_caption \
    --sd_device cuda \
    --use_wandb










python -u train.py \
    --train_dir ../data/original_data/UTS01/train \
    --val_dir ../data/original_data/UTS01/val \
    --test_dir ../data/original_data/UTS01/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 77 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 48 \
    --num_epochs 30 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --use_llm_rewriter \
    --output_dir output/bold_UTS01_77_caption \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name bold_UTS01_77_caption \
    --sd_device cuda \
    --use_wandb


python -u train.py \
    --train_dir ../data/original_data/UTS02/train \
    --val_dir ../data/original_data/UTS02/val \
    --test_dir ../data/original_data/UTS02/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 77 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 48 \
    --num_epochs 30 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --use_llm_rewriter \
    --output_dir output/bold_UTS02_77_caption \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name bold_UTS02_77_caption \
    --sd_device cuda \
    --use_wandb

python -u train.py \
    --train_dir ../data/original_data/UTS03/train \
    --val_dir ../data/original_data/UTS03/val \
    --test_dir ../data/original_data/UTS03/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 77 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 8 \
    --num_epochs 30 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --use_llm_rewriter \
    --output_dir output/bold_UTS03_77_caption \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name bold_UTS03_77_caption \
    --sd_device cuda \
    --use_wandb










python -u train.py \
    --train_dir ../data/pca_formatted_data/UTS01/train \
    --val_dir ../data/pca_formatted_data/UTS01/val \
    --test_dir ../data/pca_formatted_data/UTS01/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 10 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 48 \
    --num_epochs 30 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --use_llm_rewriter \
    --output_dir output/pca_UTS01_10_caption \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name pca_UTS01_10_caption \
    --sd_device cuda \
    --use_wandb


python -u train.py \
    --train_dir ../data/pca_formatted_data/UTS02/train \
    --val_dir ../data/pca_formatted_data/UTS02/val \
    --test_dir ../data/pca_formatted_data/UTS02/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 10 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 48 \
    --num_epochs 30 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --use_llm_rewriter \
    --output_dir output/pca_UTS02_10_caption \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name pca_UTS02_10_caption \
    --sd_device cuda \
    --use_wandb

python -u train.py \
    --train_dir ../data/pca_formatted_data/UTS03/train \
    --val_dir ../data/pca_formatted_data/UTS03/val \
    --test_dir ../data/pca_formatted_data/UTS03/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 10 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 16 \
    --num_epochs 30 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --use_llm_rewriter \
    --output_dir output/pca_UTS03_10_caption \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name pca_UTS03_10_caption \
    --sd_device cuda \
    --use_wandb










python -u train.py \
    --train_dir ../data/original_data/UTS01/train \
    --val_dir ../data/original_data/UTS01/val \
    --test_dir ../data/original_data/UTS01/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 10 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 48 \
    --num_epochs 30 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --use_llm_rewriter \
    --output_dir output/bold_UTS01_10_caption \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name bold_UTS01_10_caption \
    --sd_device cuda \
    --use_wandb


python -u train.py \
    --train_dir ../data/original_data/UTS02/train \
    --val_dir ../data/original_data/UTS02/val \
    --test_dir ../data/original_data/UTS02/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 10 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 48 \
    --num_epochs 30 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --use_llm_rewriter \
    --output_dir output/bold_UTS02_10_caption \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name bold_UTS02_10_caption \
    --sd_device cuda \
    --use_wandb

python -u train.py \
    --train_dir ../data/original_data/UTS03/train \
    --val_dir ../data/original_data/UTS03/val \
    --test_dir ../data/original_data/UTS03/test \
    --textgrid_dir ../data/TextGrids \
    --segment_len_tr_max 30 \
    --segment_len_tr_min 15 \
    --train_samples_per_epoch 10000 \
    --val_samples_per_epoch 2000 \
    --test_samples_per_epoch 2000 \
    --encoder_seq_len 32 \
    --pred_seq_len 10 \
    --d_model 512 \
    --d_hidden_enc 1024 \
    --n_heads 4 \
    --num_layers 2 \
    --dim_feedforward 1024 \
    --dropout 0.1 \
    --batch_size 8 \
    --num_epochs 30 \
    --val_freq 1 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --max_grad_norm 1.0 \
    --log_every 10 \
    --num_workers 1 \
    --use_llm_rewriter \
    --output_dir output/bold_UTS03_10_caption \
    --wandb_project brain-clip-results \
    --wandb_entity kevin_ai \
    --wandb_run_name bold_UTS03_10_caption \
    --sd_device cuda \
    --use_wandb