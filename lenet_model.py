import os
from munch import Munch

import torch
import time
from torch import nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

from fedlab.models.LeNet import LeNet5
from fedlab.models.GoogleNet_Feature import MNISTFeatureExtractor
from fedlab.models.mlp import MLP
from fedlab.contrib.algorithm.basic_server import SyncServerHandler
from fedlab.contrib.algorithm.basic_client import CustomSerialClientTrainer
from fedlab.contrib.dataset.pathological_mnist import PathologicalMNIST

from fedlab.utils.functional import evaluate, setup_seed
from fedlab.contrib.algorithm.fedprox import FedProxServerHandler, FedProxSerialClientTrainer
from fedlab.contrib.algorithm.scaffold import ScaffoldSerialClientTrainer, ScaffoldServerHandler
from fedlab.contrib.algorithm.fednova import FedNovaSerialClientTrainer, FedNovaServerHandler
from fedlab.contrib.algorithm.feddyn import FedDynSerialClientTrainer, FedDynServerHandler

from torch import serialization
from fedlab.contrib.dataset.basic_dataset import BaseDataset, EnhancedDataset

# 在程序最开始执行
serialization.add_safe_globals([BaseDataset])

args = Munch()
args.total_client = 50
args.com_round = 10000
args.sample_ratio = 0.2
args.batch_size = 600
args.epochs = 10
args.lr = 0.05

args.preprocess = False
args.seed = 0

args.alg = "fedavg"  # fedavg, fedprox, scaffold, fednova, feddyn
# optim parameter

args.mu = 0.1  # fedprox
args.alpha = 0.01  # feddyn

setup_seed(args.seed)
#原始数据
test_data_ori = torchvision.datasets.MNIST(root="./datasets/mnist",
                                       train=False,
                                       download = True,
                                       transform=transforms.ToTensor())
test_loader_ori = DataLoader(test_data_ori, batch_size=1024)

extractor = MNISTFeatureExtractor(pretrained=True,
                                  aux_logits=False,
                                  output_channels=3,
                                  output_size=(28,28))

test_data_enh =  EnhancedDataset(
    base_dataset=test_data_ori,  # 原始 MNIST 测试集
    extractor=extractor,
    batch_size=1024
)
test_loader_enh = DataLoader(test_data_enh, batch_size=1024)

local_model = LeNet5()
global_model = MLP(784, 10)
# model = CNN_MNIST()

if args.alg == "fedavg":
    handler = SyncServerHandler(model=global_model,
                                global_round=args.com_round,
                                sample_ratio=args.sample_ratio)
    trainer = CustomSerialClientTrainer(global_model, local_model, args.total_client, cuda=True, device=torch.device("cuda:1"),extractor=extractor)
    trainer.setup_optim(args.epochs, args.batch_size, args.lr)
    trainer.setup_optim_local(args.epochs, args.batch_size, args.lr)

if args.alg == "fedprox":
    handler = FedProxServerHandler(model=global_model,
                                   global_round=args.com_round,
                                   sample_ratio=args.sample_ratio)
    trainer = FedProxSerialClientTrainer(global_model, args.total_client, cuda=True)
    trainer.setup_optim(args.epochs, args.batch_size, args.lr, mu=args.mu)

if args.alg == "scaffold":
    handler = ScaffoldServerHandler(model=global_model,
                                    global_round=args.com_round,
                                    sample_ratio=args.sample_ratio)
    handler.setup_optim(lr=args.lr)

    trainer = ScaffoldSerialClientTrainer(global_model, args.total_client, cuda=True)
    trainer.setup_optim(args.epochs, args.batch_size, args.lr)

if args.alg == "fednova":
    handler = FedNovaServerHandler(model=global_model,
                                   global_round=args.com_round,
                                   sample_ratio=args.sample_ratio)
    handler.setup_optim()
    trainer = FedNovaSerialClientTrainer(global_model, args.total_client, cuda=True)
    trainer.setup_optim(args.epochs, args.batch_size, args.lr)

if args.alg == "feddyn":
    handler = FedDynServerHandler(model=global_model,
                                  global_round=args.com_round,
                                  sample_ratio=args.sample_ratio)
    handler.setup_optim(alpha=args.alpha)
    trainer = FedDynSerialClientTrainer(global_model, args.total_client, cuda=True)
    trainer.setup_optim(args.epochs, args.batch_size, args.lr, args.alpha)

mnist = PathologicalMNIST(root='./datasets/mnist/', 
                          path="./datasets/mnist/pathmnist", 
                          num_clients=args.total_client, 
                          shards=200,
                          enhancer=extractor)
mnist.preprocess(download=True)
trainer.setup_dataset(mnist)

round_num = 1
accuracy_global = []
accuracy_pfl = []
handler.num_clients = trainer.num_clients


while handler.if_stop is False:
    # server side
    sampled_clients = handler.sample_clients()
    broadcast = handler.downlink_package

    # client side
    # global and local model training
    trainer.local_process(broadcast, sampled_clients,  local_id_list=list(range(handler.num_clients)))
 
    uploads = trainer.uplink_package


    # server side
    for pack in uploads:
        handler.load(pack)

    loss, acc = evaluate(handler._model, nn.CrossEntropyLoss(), test_loader_ori)
    loss_ori, acc_ori = evaluate(trainer._local_model, nn.CrossEntropyLoss(), test_loader_ori)
    loss_enh, acc_enh = evaluate(trainer._local_model, nn.CrossEntropyLoss(), test_loader_enh)
    weighted_loss = 1/2*loss_ori + 1/2*loss_enh
    accuracy_global.append(acc)
    accuracy_pfl.append(weighted_loss)
    print(f"Round {round_num}, Test Accuracy: {acc:.4f}, "
          f"Local Weighted Loss: {weighted_loss:.4f}"
          f"(ori{loss_ori:.4f},enh{loss_enh:.4f})")
    if acc >= 0.97:
        break
    round_num += 1
os.makedirs("./exp_logs", exist_ok=True)

torch.save(
    accuracy_global, "./exp_logs/{}, accuracy_{}_B{}_S{}_R{}_Seed{}_T{}.pkl".format(
        args.alg, "mnist", args.batch_size, args.sample_ratio, args.com_round,
        args.seed, time.strftime("%Y-%m-%d-%H:%M:%S")))
