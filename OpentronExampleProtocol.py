from opentrons import protocol_api
import json
from pathlib import Path
import numpy as np
metadata = {
    "protocolName": "AuNP with NaCl and PEG3k",
    "description": """This protocol is for running an experiment on the
                    aggregation behavior of AuNP in the presence of electrostatic screening
                    from NaCl and depletion force from PEG3k separately""",
    "author": "Jamie Stenwick"
    }
requirements = {"robotType": "OT-2", "apiLevel": "2.24"}

def pip_liquid(liquid, source, destination, small_pip, big_pip):
    small_pip.flow_rate.blow_out = 120
    big_pip.flow_rate.blow_out = 120
    for i in range(liquid.shape[0]):
        for j in range(liquid.shape[1]):
            #reservoir_height = source.height_from_volume(source.current_liquid_volume())
            #well_height = destination.height_from_volume(destination.current_liquid_volume())
            if liquid[i][j] == 0:
                continue
            if liquid[i][j] <= 30:
                if small_pip.has_tip == False:
                    small_pip.pick_up_tip()

                if liquid[0][0] == 160:
                    small_pip.aspirate(liquid[i][j], source.bottom(12))
                    small_pip.dispense(liquid[i][j], destination.rows()[i][j].top())
                    small_pip.blow_out()
                    #AuNP_protocol_1.delay(seconds=1)
                else:
                    if liquid[i][j] > 20:
                        small_pip.aspirate(liquid[i][j] - 20, source.bottom(12))
                        small_pip.dispense(liquid[i][j] - 20, destination.rows()[i][j].top())
                        small_pip.blow_out()
                        #AuNP_protocol_1.delay(seconds=1)
                        small_pip.aspirate(20, source.bottom(12))
                        small_pip.dispense(20, destination.rows()[i][j].top())
                        small_pip.blow_out()
                        #AuNP_protocol_1.delay(seconds=1)
                    else:
                        small_pip.aspirate(liquid[i][j], source.bottom(12))
                        small_pip.dispense(liquid[i][j], destination.rows()[i][j].top())
                        small_pip.blow_out()
                        #AuNP_protocol_1.delay(seconds=1)
                #small_pip.transfer(liquid[i][j], source.bottom(20), destination.rows()[i][j].bottom(10), new_tip = "never")
            else:
                if big_pip.has_tip == False:
                    big_pip.pick_up_tip()
                if liquid[0][0] == 160:
                    big_pip.aspirate(liquid[i][j], source.bottom(12))
                    big_pip.dispense(liquid[i][j], destination.rows()[i][j].top())
                    big_pip.blow_out()
                else:
                    big_pip.aspirate(liquid[i][j], source.bottom(12))
                    big_pip.dispense(liquid[i][j], destination.rows()[i][j].top())
                    big_pip.blow_out()
                #big_pip.transfer(liquid[i][j], source, destination.rows()[i][j].bottom(10), new_tip = "never")

    if small_pip.has_tip:
        small_pip.drop_tip()

    if big_pip.has_tip:
        big_pip.drop_tip()

def run(AuNP_protocol_1: protocol_api.ProtocolContext):
    '''
    labware_path = Path(__file__).resolve().parent / "20mlscintillation_12_wellplate_18000ul.json"
    with labware_path.open("20mlscintillation_12_wellplate_18000ul.json") as f:
        labware_def = json.load(f)

    plate = protocol.load_labware_from_definition(
        labware_def,
        location="9"
    )

    '''
    '''
    In this case we assign the AuNP solution to reservoir A1,
    NaCl to reservoir B1, PEG3k to reservoir C1, and water to reservoir D1
    I figured out halfway thru it's easier to just construct 2d arrays of all the values
    and then go thru all of them who cares if you do O(N) boolean checks
    '''
    #Construct 2D arrays of every component from the spreadsheet
    AuNP_vols = np.array([np.full(8, 160), np.full(8, 160), np.full(8, 160)])

    Water_vols = np.array([np.linspace(35,0,8), np.linspace(35,0,8), np.linspace(35,0,8)])

    NaCl_vols = np.full((3,8), 200) - AuNP_vols - Water_vols

    #PEG_vols = np.array([np.zeros(12),np.linspace(78,100,12)])

    #Loading Containers into Deck Slots
    tips_300 = AuNP_protocol_1.load_labware("opentrons_96_tiprack_300ul", 11)
    tips_20 = AuNP_protocol_1.load_labware("opentrons_96_tiprack_20ul", 10)
    reservoir = AuNP_protocol_1.load_labware("20mlscintillation_12_wellplate_18000ul", 9)
    plate = AuNP_protocol_1.load_labware("nest_96_wellplate_200ul_flat", 8)

    #Loading Liquids
    '''
    water = AuNP_protocol_1.define_liquid(name="H2O")
    for i in range(2):
        for j in range(12):
            plate.rows()[i][j].load_liquid(water, 0)
    '''
    #Loading pipettes
    pipette_300 = AuNP_protocol_1.load_instrument("p300_single_gen2", "right", tip_racks=[tips_300])
    pipette_20 = AuNP_protocol_1.load_instrument("p20_single_gen2", "left", tip_racks=[tips_20])

    #First putting all the water in wells
    pip_liquid(Water_vols, reservoir.wells()[3], plate, pipette_20, pipette_300)

    #Now the NaCl
    pip_liquid(NaCl_vols, reservoir.wells()[1], plate, pipette_20, pipette_300)

    #Now the PEG
    #pip_liquid(PEG_vols, reservoir.wells()[2], plate, pipette_20, pipette_300)

    #Now the Gold
    pip_liquid(AuNP_vols, reservoir.wells()[0], plate, pipette_20, pipette_300)
