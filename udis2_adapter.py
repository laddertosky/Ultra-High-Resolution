import logging
import random

import cv2
import numpy as np
import torch
import torch.optim as optim
import torchvision.transforms as T
from torch.types import Tensor

from UDIS2.Composition.Codes.network import Network as Composition_Network
from UDIS2.Composition.Codes.network import build_model as Composition_run
from UDIS2.Warp.Codes.loss import cal_lp_loss2 as Warp_lp_loss
from UDIS2.Warp.Codes.network import Network as Warp_Network
from UDIS2.Warp.Codes.network import build_new_ft_model as Warp_finetune
from UDIS2.Warp.Codes.network import get_stitched_result as Warp_run

Status_OK = 0
Status_LossTooHigh = 4
Status_BadOutputSize = 5
Status_UnknownError = 6

resize_512 = T.Resize((512,512))

def _to_tensor(image: cv2.typing.MatLike) -> Tensor:
    image = image.astype(dtype=np.float32)
    image = (image / 127.5) - 1.0
    image = np.transpose(image, [2, 0, 1])
    tensor = torch.tensor(image).unsqueeze(0)
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    return tensor

class UDIS_Stitcher:

    def __init__(self, warp_model_path: str, composition_model_path: str, warp_max_iter: int, loss_threshold: float, apply_perturbation: bool):
        self.warp_model_path = warp_model_path
        self.composition_model_path = composition_model_path
        self.warp_max_iter = warp_max_iter
        self.warp_network = None
        self.composition_network = None
        self.loss_threshold = loss_threshold
        self.apply_perturbation = apply_perturbation

    def _load_warp_model(self):
        if self.warp_network is None:
            map_location = None if torch.cuda.is_available() else "cpu"
            warp_checkpoint = torch.load(self.warp_model_path, map_location=map_location)
            self.warp_network = Warp_Network()
            if torch.cuda.is_available():
                self.warp_network = self.warp_network.cuda()
            self.warp_optimizer = optim.Adam(self.warp_network.parameters(), lr=1e-4, betas=(0.9, 0.999), eps=1e-08)
            self.warp_scheduler = optim.lr_scheduler.ExponentialLR(self.warp_optimizer, gamma=0.97)
            self.warp_network.load_state_dict(warp_checkpoint['model'])
            self.warp_optimizer.load_state_dict(warp_checkpoint['optimizer'])
            self.warp_start_epoch = warp_checkpoint['epoch']
            self.warp_scheduler.last_epoch = self.warp_start_epoch
            self.warp_network.train()
            logging.info(f"{self.warp_model_path} is loaded as warping model.")

    def _unload_warp_model(self):
        if self.warp_network is not None:
            del self.warp_network
            del self.warp_optimizer
            del self.warp_scheduler
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logging.info("Warping model unloaded from memory.")
            self.warp_network = None

    def _load_composition_model(self):
        if self.composition_network is None:
            map_location = None if torch.cuda.is_available() else "cpu"
            composition_checkpoint = torch.load(self.composition_model_path, map_location=map_location)
            self.composition_network = Composition_Network()
            if torch.cuda.is_available():
                self.composition_network = self.composition_network.cuda()
            self.composition_network.load_state_dict(composition_checkpoint['model'])
            self.composition_network.eval()
            logging.info(f"{self.composition_model_path} is loaded as composition model.")

    def _unload_composition_model(self):
        if self.composition_network is not None:
            del self.composition_network
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logging.info("Composition model unloaded from memory.")
            self.composition_network = None


    def _finetune(self, image1_tensor: Tensor, image2_tensor: Tensor) -> tuple[Tensor, Tensor, float]:
        self._unload_warp_model()
        self._load_warp_model()  # Ensure warp model is loaded
        loss_list = []
        input1_tensor_512 = resize_512(image1_tensor)
        input2_tensor_512 = resize_512(image2_tensor)
        current_iter = 0

        def _can_stop():
            # good enough with pretrained model
            if current_iter == 1 and loss_list[-1] <= self.loss_threshold: 
                return True
            if current_iter >= self.warp_max_iter:
                return True
            if current_iter >= 4 and \
                torch.abs(loss_list[current_iter-4]-loss_list[current_iter-3]) <= 1e-4 \
                and torch.abs(loss_list[current_iter-3]-loss_list[current_iter-2]) <= 1e-4 \
                and torch.abs(loss_list[current_iter-2]-loss_list[current_iter-1]) <= 1e-4:
                return True
            return False

        while True:
            self.warp_optimizer.zero_grad()
            batch_out = Warp_finetune(self.warp_network, input1_tensor_512, input2_tensor_512)
            warp_mesh = batch_out['warp_mesh']
            warp_mesh_mask = batch_out['warp_mesh_mask']
            rigid_mesh = batch_out['rigid_mesh']
            mesh = batch_out['mesh']

            total_loss = Warp_lp_loss(input1_tensor_512, warp_mesh, warp_mesh_mask)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.warp_network.parameters(), max_norm=3, norm_type=2)
            self.warp_optimizer.step()

            if current_iter % 10 == 0:
                logging.info("Training: Iteration[{:0>3}/{:0>3}] Total Loss: {:.4f} lr={:.8f}"
                             .format(current_iter, self.warp_max_iter, total_loss, self.warp_optimizer.state_dict()['param_groups'][0]['lr']))

            loss_list.append(total_loss)
            current_iter += 1
            self.warp_scheduler.step()

            if _can_stop():
                logging.info("Training: Iteration[{:0>3}/{:0>3}] Total Loss: {:.4f} lr={:.8f}"
                             .format(current_iter, self.warp_max_iter, total_loss, self.warp_optimizer.state_dict()['param_groups'][0]['lr']))

                return mesh, rigid_mesh, total_loss.item()

    def _apply_perturbation(self, image: cv2.typing.MatLike, perturb=0.05) -> cv2.typing.MatLike:
        height, width = image.shape[:2]
        
        random_skew = random.uniform(-perturb, perturb)
        random_trans = random.uniform(0, 5)
        # perturbation matrix
        perturbation_matrix = np.array([
            [1, random_skew, random_trans],  # slight skew and shift in x
            [random_skew, 1, random_trans],  # slight skew and shift in y
            [0, 0, 1]
        ], dtype=np.float32)
        
        # apply warp perspective
        perturbed_image = cv2.warpPerspective(
            image, 
            perturbation_matrix, 
            (width, height), 
            flags=cv2.INTER_LINEAR, 
            borderMode=cv2.BORDER_CONSTANT, 
            borderValue=(0, 0, 0)  # Background color if outside boundaries
        )
        return perturbed_image


    def stitch(self, images: list[cv2.typing.MatLike]) -> tuple[int, cv2.typing.MatLike]:
        if len(images) != 2:
            raise RuntimeError("Only support 2 images stitching.")

        image1_tensor = _to_tensor(images[0])
        image2_tensor = None
        image2_tensor = _to_tensor(self._apply_perturbation(images[1])) if self.apply_perturbation else _to_tensor(images[1])

        try:
            mesh, rigid_mesh, final_loss = self._finetune(image1_tensor, image2_tensor)
            if final_loss > self.loss_threshold:
                return Status_LossTooHigh, np.zeros_like(images[0])

            self._load_composition_model()  # Load composition model for stitching
            with torch.no_grad():
                warp_output = Warp_run(input1_tensor=image1_tensor, input2_tensor=image2_tensor, rigid_mesh=rigid_mesh, mesh=mesh, draw=False)
                if warp_output is None:
                    return Status_BadOutputSize, np.zeros_like(images[0])

                warp1 = warp_output['warp1'].round_().div_(127.5).sub_(1.0)
                warp2 = warp_output['warp2'].round_().div_(127.5).sub_(1.0)
                mask1 = warp_output['mask1'].round_().div_(255.0)
                mask2 = warp_output['mask2'].round_().div_(255.0)

                composition_output = Composition_run(net=self.composition_network, warp1_tensor=warp1, warp2_tensor=warp2, mask1_tensor=mask1, mask2_tensor=mask2)
                stitched = composition_output['stitched_image'][0].add_(1.0).mul_(127.5).round_().cpu().detach().numpy().transpose(1, 2, 0)
                return Status_OK, stitched

        except Exception as e:
            logging.error(f"Exception caught: {e}")
            import traceback
            traceback.print_exc()
            return Status_UnknownError, np.zeros_like(images[0])

        finally:
            self._unload_composition_model()  # Ensure composition model is unloaded

    def setPanoConfidenceThresh(self, _):
        pass

