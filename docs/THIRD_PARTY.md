# Third-party material

The traction model was developed from the MathWorks HEV PMSM Drive Test Harness and uses
MathWorks Simulink, Simscape and Simscape Electrical blocks. The repository license applies
only to original source in this project; it does not replace MathWorks product or example
terms. Users need appropriately licensed MathWorks products (R2024b) to open, simulate or
rebuild the models. `model/source/SiC_EV_Electrothermal_Model.slx` is the starting point from
which `model/build_v3_model.m` builds `model/SiC_EV_ET_v3.slx`.

Device data (`model/v3_device_data.m`, `py/devdata.py`) were transcribed and approximated
from the Infineon HybridPACK Drive CoolSiC FS03MR12A6MA1B datasheet (Rev. 1.00). Infineon
names and marks belong to their owner. No vendor simulation model is redistributed.

The microcontroller benchmark is built with arduino-cli and the Espressif esp32 Arduino core
(4.0.0); neither is redistributed here.
