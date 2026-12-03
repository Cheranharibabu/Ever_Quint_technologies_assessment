"""Mapping from ImageNet-1k class indices (0..999) to intuitive general types."""

from typing import Set


_CAR_INDICES: Set[int] = {407, 436, 468, 511, 573, 575, 609, 656, 661, 751, 817}
_TRUCK_BUS_INDICES: Set[int] = {555, 561, 569, 654, 675, 717, 734, 757, 864, 866, 867, 874}
_AIRCRAFT_INDICES: Set[int] = {404, 405, 895}
_BOAT_INDICES: Set[int] = {403, 472, 484, 510, 554, 576, 625, 628, 724, 780, 814, 833, 871, 914}
_BIKE_INDICES: Set[int] = {444, 665, 670, 671, 870}
_ELECTRONICS_INDICES: Set[int] = {
    482, 485, 487, 508, 527, 528, 530, 548, 590, 605, 620, 662,
    664, 681, 688, 713, 742, 759, 761, 782, 810, 848, 851, 878,
}
_INSTRUMENT_INDICES: Set[int] = {
    401, 402, 420, 432, 486, 494, 513, 541, 542, 558, 566, 577, 579,
    593, 594, 641, 642, 683, 684, 687, 699, 776, 822, 875, 881, 889,
}


def get_imagenet_general_type(class_idx: int) -> str:
    """Map an ImageNet-1k class index (0..999) to a broad, human-friendly category/type."""
    if 0 <= class_idx <= 6 or 389 <= class_idx <= 397:
        return "Fish"
    if 7 <= class_idx <= 24 or 80 <= class_idx <= 100 or 127 <= class_idx <= 146:
        return "Bird"
    if 25 <= class_idx <= 29:
        return "Amphibian"
    if 30 <= class_idx <= 32:
        return "Frog"
    if 33 <= class_idx <= 37:
        return "Turtle"
    if 38 <= class_idx <= 50:
        return "Reptile"
    if 52 <= class_idx <= 68:
        return "Snake"
    if 69 <= class_idx <= 79 or class_idx == 815:
        return "Spider"
    if 118 <= class_idx <= 126:
        return "Crustacean"
    if 147 <= class_idx <= 150:
        return "Marine Mammal"
    if 151 <= class_idx <= 268:
        return "Dog"
    if 269 <= class_idx <= 275:
        return "Wolf / Wild Dog"
    if 277 <= class_idx <= 280:
        return "Fox"
    if 281 <= class_idx <= 285:
        return "Cat"
    if 286 <= class_idx <= 293:
        return "Big Cat"
    if 294 <= class_idx <= 297:
        return "Bear"
    if 300 <= class_idx <= 326:
        return "Insect"
    if 330 <= class_idx <= 332:
        return "Rabbit"
    if 333 <= class_idx <= 338:
        return "Rodent"
    if class_idx == 339:
        return "Horse"
    if class_idx == 340:
        return "Zebra"
    if 341 <= class_idx <= 343:
        return "Pig / Boar"
    if 344 <= class_idx <= 347:
        return "Cattle"
    if 348 <= class_idx <= 353:
        return "Sheep / Goat / Deer"
    if 354 <= class_idx <= 355:
        return "Camel / Llama"
    if 365 <= class_idx <= 369:
        return "Monkey / Ape"
    if 370 <= class_idx <= 384:
        return "Monkey"
    if 385 <= class_idx <= 386:
        return "Elephant"
    if 387 <= class_idx <= 388:
        return "Panda"
    if 0 <= class_idx <= 397:
        return "Animal"

    if class_idx in _CAR_INDICES:
        return "Car"
    if class_idx in _TRUCK_BUS_INDICES:
        return "Truck / Bus"
    if class_idx in _AIRCRAFT_INDICES:
        return "Airplane"
    if class_idx in _BOAT_INDICES:
        return "Boat / Ship"
    if class_idx in _BIKE_INDICES:
        return "Bicycle / Motorcycle"
    if class_idx in _ELECTRONICS_INDICES:
        return "Electronics"
    if class_idx in _INSTRUMENT_INDICES:
        return "Musical Instrument"
    if 948 <= class_idx <= 957:
        return "Fruit"
    if 936 <= class_idx <= 947:
        return "Vegetable"
    if 923 <= class_idx <= 935 or 959 <= class_idx <= 969:
        return "Food & Drink"
    if 970 <= class_idx <= 980:
        return "Nature / Landscape"
    if 984 <= class_idx <= 997:
        return "Plant / Fungus"
    return "Object"
