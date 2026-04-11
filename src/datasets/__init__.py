from .airfoil import airfoilDataPipe
from .cylinder_flow import cylinderDataPipe
from .GS import GSDataPipe
# from .cylinder_flow_AB import cylinderDataPipeAB

DATSET_HANDLER = {
    "airfoil": airfoilDataPipe, 
    "cylinder_flow": cylinderDataPipe, 
    "airway": cylinderDataPipe,
    "concentration":cylinderDataPipe,
    "GS":GSDataPipe
    }