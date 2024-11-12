import os
import shutil
import uuid

from datetime import datetime

import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger, TestTubeLogger

from source.experiments import *
from source.utils.rules import check_all_rules, pack_submission
from source.utils.config import command_line_parser

import pdb
import random
import numpy as np
# from torch.utils.tensorboard import SummaryWriter
# from torchsummary import summary

# def inspect_model_layers(model, input_tensor):
#     x = input_tensor
#     for i, layer in enumerate(model.children()):
#         try:
#             x = layer(x)
#             print(f"Layer {i} ({layer.__class__.__name__}) output shape: {x.shape}")
#         except Exception as e:
#             print(f"Error in layer {i} ({layer.__class__.__name__}): {e}")
#             break  # st

def main():
    cfg = command_line_parser()
    TEAM_ID = int(os.environ.get("TEAM_ID", "0"))

    # Remove previous logs and check file structure
    if os.path.isdir(cfg.log_dir):
        shutil.rmtree(cfg.log_dir)
    check_all_rules(cfg)

    # Resolve name task
    experiment_name = "Experiment" + "".join(sorted([s.capitalize() for s in cfg.tasks]))
    model = eval(experiment_name)(cfg)

    # assume input_tensor is the input of model
    # input_tensor = torch.randn(1, 3, 224, 224) 
    # inspect_model_layers(model, input_tensor)
    # pdb.set_trace()

    # dummy_input = torch.randn(16, 3, 256, 256)
    # pdb.set_trace()
    # Tensorboard
    # traced_model = torch.jit.trace(model.net, dummy_input)
    # writer = SummaryWriter("logs/fit")
    # writer.add_graph(traced_model, dummy_input)
    
    # ONNX
    # torch.onnx.export(model.net, dummy_input, "model.onnx", opset_version=11)

    # TorchSummary
    # model.net = model.net.to(torch.device('cuda'))
    # summary(model.net, (3, 256, 256), device='cuda')
    # pdb.set_trace()


    timestamp = datetime.now().strftime('%m%d-%H%M')
    run_name = f'T{TEAM_ID:02d}_{timestamp}_{cfg.name}_{str(uuid.uuid4())[:5]}'

    tube_logger = TestTubeLogger(
        save_dir=cfg.log_dir,
        name='tube',
        version=0,
    )
    wandb_logger = WandbLogger(
        name=run_name,
        project='CVAIAC-Ex1',
        )

    checkpoint_local_callback = ModelCheckpoint(
        dirpath=os.path.join(cfg.log_dir, 'checkpoints'),
        save_last=False,
        save_top_k=1,
        monitor='metrics_summary/total',
        mode='max',
    )

    # Log information to wandb
    meta = {
        "Team_Id": TEAM_ID
    }
    wandb_logger.log_hyperparams(meta)

    trainer = Trainer(
        logger=[wandb_logger, tube_logger],
        callbacks=[checkpoint_local_callback],
        gpus='-1' if torch.cuda.is_available() else None,
        resume_from_checkpoint=cfg.resume,
        max_epochs=cfg.num_epochs,
        distributed_backend=None,
        weights_summary=None,
        weights_save_path=None,
        num_sanity_val_steps=1,
        precision=16 if cfg.optimizer_float_16 else 32,
        progress_bar_refresh_rate=100,
        log_every_n_steps=50,
        # # Uncomment the following options if you want to try out framework changes without training too long
        # limit_train_batches=200,
        # limit_val_batches=10,
        # limit_test_batches=10,
        # log_every_n_steps=10,
    )

    # pdb.set_trace()
    if not cfg.prepare_submission:
        trainer.fit(model)

    # prepare submission archive with predictions, source code, training log, and the model
    dir_pred = os.path.join(cfg.log_dir, 'predictions')
    shutil.rmtree(dir_pred, ignore_errors=True)
    trainer.test(model)
    pack_submission(cfg.log_dir, submission_name=f"submission_{run_name}.zip")


if __name__ == '__main__':
    seed = 123
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)
    main()
