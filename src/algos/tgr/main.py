# -*- coding: utf-8 -*-
import sys
import torch
import os
import argparse

os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
code_path = '/root/TGR-Net'
sys.path.append(code_path)
sys.path.append(os.path.join(code_path, "src"))
sys.path.append(os.path.join(code_path, "clip"))

from trainer import Trainer

class Options:
    """ Parameter Configuration for TGR-Net """
    def __init__(self):
        parser = argparse.ArgumentParser(description='DePro-Final-Clean')
        
        parser.add_argument('--epochs', type=int, default=20)
        parser.add_argument('--early_stop', type=int, default=5)
        parser.add_argument('--batch_size', default=60, type=int)
        parser.add_argument('--lr', type=float, default=1e-4)
        parser.add_argument('--optimizer', type=str, default='adam')
        parser.add_argument('--l2_reg', default=0.0, type=float)
        parser.add_argument('--momentum', type=float, default=0.9)
        parser.add_argument('--num_workers', type=int, default=6)
        parser.add_argument('--seed', type=int, default=0)
        parser.add_argument('--log_name', type=str, default='log')
        parser.add_argument('--log_interval', type=int, default=100)
        
        parser.add_argument('--clip_backbone', type=str, default='ViT-B/32')
        parser.add_argument('--image_size', default=224, type=int)
        parser.add_argument('--code_path', default=code_path, type=str)
        parser.add_argument('--dataset_path', default='/root/DePro/src/data', type=str)
        parser.add_argument('--dataset', default='DomainCOCO')
        parser.add_argument('--seen_domain', default='quickdraw')
        parser.add_argument('--holdout_domain', default='sketch')
        parser.add_argument('--gallery_domain', default='real')
        parser.add_argument('--include_auxillary_domains', choices=[0, 1], default=1, type=int)
        
        parser.add_argument('--text', default="DCoOp")
        parser.add_argument('--textNumTokens', default=1, type=int)
        parser.add_argument('--vptNumTokens', default=4, type=int)
        parser.add_argument('--VL_independent', action="store_false")
        parser.add_argument('--generator_layer', default=2, type=int)
        parser.add_argument('--domain_specific_trick', action="store_true")
        parser.add_argument('--disable_first_pre_ln', action="store_true")
        parser.add_argument('--first_init', default='xavier')
        parser.add_argument('--second_init', default="xavier")
        parser.add_argument('--ln_trick', action="store_true")
        parser.add_argument('--decouple', action="store_true")
        parser.add_argument('--triplet', action="store_true")
        
        parser.add_argument('--rectify_beta', type=float, default=0.3)
        parser.add_argument('--text_dropout_rate', type=float, default=0.5)
        parser.add_argument('--disable_beta_warmup', action='store_true')

        parser.add_argument('--enable_consistency', action='store_true')
        parser.add_argument('--consistency_weight', type=float, default=10.0)
        parser.add_argument('--test_pseudo_label', action='store_true')
        
        parser.add_argument('--test_multiscale', action='store_true')
        parser.add_argument('--gallery_beta', type=float, default=0.1)

        self.parser = parser

    def parse(self):
        return self.parser.parse_args()

def main(args):
    trainer = Trainer(args)
    trainer.do_training()

if __name__ == '__main__':
    torch.backends.cudnn.benchmark = True
    args = Options().parse()
    print('Parameters:\t' + str(args))
    main(args)