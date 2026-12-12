#!/bin/bash
mamba init
mamba activate fast_acv

python train_sceneflow.py --logdir ./exp/for_test/sceneflow/first/

python train_sceneflow.py --logdir ./exp/for_test/sceneflow/second/ \
                          --loadckpt ./exp/for_test/sceneflow/first/checkpoint_000019.ckpt

python train_kitti.py --logdir ./exp/for_test/kitti/ \
                      --loadckpt ./exp/for_test/sceneflow/second/checkpoint_000019.ckpt