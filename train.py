import argparse
import copy
import numpy as np
import torch
np.float = float
from logging import getLogger
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.trainer import Trainer
from recbole.utils import init_logger, init_seed, set_color
import recbole.evaluator.collector
from equip import EQUIP, build_config


def _collect(self):
    for key in self.data_struct._data_dict:
        value = self.data_struct._data_dict[key]
        self.data_struct._data_dict[key] = value.cpu() if isinstance(value, torch.Tensor) else value
    result = copy.deepcopy(self.data_struct)
    for key in ("rec.topk", "rec.meanrank", "rec.score", "rec.items", "data.label"):
        if key in self.data_struct:
            del self.data_struct[key]
    return result


recbole.evaluator.collector.Collector.get_data_struct = _collect


def main():
    seed_config = build_config({"engine_mode": "curve"})
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, metavar="NAME",
                        help="Dataset name matching dataset/NAME/NAME.inter")
    parser.add_argument("--chebyshev_order", "-co", type=int, default=seed_config["chebyshev_order"])
    parser.add_argument("--chebyshev_nodes", "-cn", type=int, default=seed_config["chebyshev_nodes"])
    parser.add_argument("--eta_ratio", "-er", type=float, default=None)
    parser.add_argument("--power_iterations", "-pi", type=int, default=seed_config["power_iterations"])
    parser.add_argument("--power_safety_factor", "-psf", type=float, default=seed_config["power_safety_factor"])
    args = parser.parse_args()
    overrides = {key: value for key, value in vars(args).items() if value is not None}
    if "eta_ratio" in overrides:
        overrides["eta_ratio_ui"] = overrides["eta_ratio"]
        overrides["eta_ratio_iu"] = overrides["eta_ratio"]
    config = Config(model=EQUIP, config_dict=build_config(overrides), config_file_list=[])
    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)
    logger = getLogger()
    logger.info(config)
    dataset = create_dataset(config)
    logger.info(dataset)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    model = EQUIP(config, train_data.dataset).to(config["device"])
    logger.info(model)
    trainer = Trainer(config, model)
    _, best_valid_result = trainer.fit(train_data, valid_data, saved=True, show_progress=config["show_progress"])
    test_result = trainer.evaluate(test_data, load_best_model=True, show_progress=config["show_progress"])
    logger.info(set_color("best valid ", "yellow") + f": {best_valid_result}")
    logger.info(set_color("test result", "yellow") + f": {test_result}")


if __name__ == "__main__":
    main()