from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = PROJECT_ROOT / "data" / "docs"


DOCUMENTS = {
    "battery_fault_manual.txt": """Battery Fault Manual

Section 1: Voltage Fault Conditions

Voltage is the most immediate electrical indicator of unsafe lithium-ion battery operation. During discharge, any measured cell voltage below 2.5 V is classified as a deep discharge fault. In this project fault taxonomy, that condition is fault code F-02 and requires immediate disconnection of the load. Continuing to draw current below 2.5 V can drive copper dissolution, internal impedance growth, irreversible capacity loss, and in severe cases internal short circuit risk. A discharge cycle that approaches this region should be treated as unsafe even if temperature remains normal.

Voltage trend is also important. A voltage drop rate exceeding 0.05 V per cycle indicates an accelerated degradation warning. This may appear before absolute undervoltage is reached, especially in batteries with rising internal resistance. Voltage recovery after rest is another diagnostic signal. If open circuit voltage after a rest period recovers to less than 3.0 V, the cell likely has permanent capacity loss and should be removed from demanding service. During charging, any voltage above 4.3 V is overvoltage fault F-01. Charging must stop immediately because overvoltage can accelerate electrolyte oxidation, gas generation, and thermal instability.

Section 2: Complete Fault Code Reference

F-01: Overvoltage greater than 4.3 V during charge. Action: stop charging, isolate charger, verify voltage sensor calibration, and inspect charge controller settings.

F-02: Undervoltage below 2.5 V during discharge. Action: disconnect the load immediately, quarantine the cell, and do not recharge until diagnostic review.

F-03: Overcurrent greater than 2.5 A continuous. Action: reduce load, inspect current control hardware, and verify that the operating profile matches the battery rating.

F-04: Overtemperature greater than 45 C. Action: cooling required. Stop high-power operation, move the cell to a safe thermal environment, and monitor temperature decay.

F-05: Capacity fade greater than 40 percent from rated. Action: schedule replacement and prevent use in critical missions.

F-06: Impedance rise greater than 200 percent from baseline. Action: run diagnostic impedance testing and compare Re and Rct trends.

F-07: Rapid capacity drop rate greater than 2 percent per cycle. Action: alert maintenance and increase inspection frequency.

Section 3: Fault Severity Levels

Critical faults require immediate action and include F-01, F-02, and F-04. These faults can create direct safety hazards because they indicate unsafe voltage or thermal operating states. Warning faults require scheduled action and include F-03, F-05, and F-06. These faults may not demand instant shutdown in every operating mode, but they should trigger maintenance planning and reduced operating stress. Monitor faults are logged and trended; F-07 belongs in this class unless it occurs with voltage collapse, overtemperature, or severe capacity loss.

Section 4: Recommended Actions per Fault

For F-01, stop the charger, disconnect the cell from the charge bus, verify that pack voltage and cell voltage agree, and check whether the charger entered constant voltage control correctly. Escalate if the voltage remains above 4.25 V after rest. For F-02, disconnect the load, record minimum voltage, measure recovery voltage after rest, and quarantine the cell if recovery is below 3.0 V. For F-03, reduce current demand, inspect wiring, and verify load profile. For F-04, stop current flow, provide cooling, and escalate if temperature continues rising after isolation. For F-05, compare current capacity to rated capacity and schedule replacement. For F-06, repeat impedance measurement and investigate resistance growth. For F-07, validate the capacity calculation and look for sudden shifts in voltage, current, and temperature.

Section 5: Sensor Reading Interpretation

Voltage, current, and temperature must be interpreted together. Low voltage below 2.5 V with normal current indicates deep discharge. Low voltage with high current may indicate overcurrent stress plus voltage sag. High temperature above 45 C with moderate current indicates cooling failure or internal resistance growth. Overvoltage above 4.3 V during charge indicates charger control failure. Capacity fade above 40 percent combined with impedance rise above 200 percent indicates end-of-life behavior. Rapid capacity drop above 2 percent per cycle with rising thermal stress is a strong warning that the battery is degrading faster than expected and should be removed from service-critical operation.""",
    "charging_protocols.txt": """Charging Protocols for NASA ARC Battery Analysis

Section 1: Standard CC-CV Charging Protocol

Lithium-ion cells in the NASA ARC battery family are charged with a standard constant-current, constant-voltage protocol. The constant-current phase charges the cell at a 1C rate until the terminal voltage reaches 4.2 V. For a 2 Ah cell, 1C corresponds to 2 A. In practice, the charge current may be selected lower to reduce heat generation, but the control objective is the same: deliver current while voltage rises smoothly toward the upper voltage limit. Once the cell reaches 4.2 V, the charger enters the constant-voltage phase. The voltage is held at 4.2 V while current naturally tapers as the cell approaches full state of charge. The charge is complete when current drops to 0.05C, which is 0.1 A for a 2 Ah cell. A typical complete charge time is approximately 2.5 hours for a healthy 2 Ah cell. Charging should occur inside a temperature window of 10 C to 40 C.

Section 2: Temperature-Compensated Charging

Temperature compensation protects the cell from lithium plating, excessive gas generation, and accelerated degradation. Above 40 C, charge current should be reduced by 50 percent because internal side reactions become more active and heat removal becomes more difficult. Below 10 C, charge current should be reduced by 30 percent and the constant-voltage phase should be extended because charge acceptance is slower. Charging above 45 C must be suspended entirely and reported as fault F-04. The optimal charging temperature is 20 C to 25 C, where lithium transport, impedance, and thermal behavior are most stable. A charger should monitor temperature continuously and should not rely only on starting temperature.

Section 3: Capacity Thresholds and Replacement Criteria

The rated capacity for the NASA ARC test batteries is 2.0 Ah. A practical replacement threshold is 80 percent of rated capacity, or 1.6 Ah. Below this point, the battery may still operate, but voltage sag and runtime uncertainty become more significant. The end-of-life definition is often 70 percent capacity retention, or 1.4 Ah for a 2 Ah cell. A warranty-style criterion may require 80 percent retention after 500 cycles under rated operating conditions. In the NASA dataset, many cells are intentionally cycled until failure or near-failure, so the observed capacity trajectory is expected to cross maintenance and end-of-life thresholds.

Section 4: Fast Charging Considerations

Fast charging can be useful during emergency operation but should not be the routine charging method for cells used in reliability-sensitive systems. The maximum fast charge rate is 2C, equivalent to 4.0 A for a 2 Ah cell. Fast charging accelerates degradation by approximately 15 to 20 percent because higher current increases polarization, heat generation, and lithium plating risk. It should be reserved for operational cases where rapid availability matters more than long-term life. Temperature monitoring is mandatory during fast charge. If cell temperature rises quickly or approaches 40 C, the charger should reduce current. If temperature exceeds 45 C, charging must stop and fault F-04 should be recorded.

Section 5: State of Charge Management

State of charge management affects both performance and life. The optimal storage SOC is 40 to 60 percent because this range reduces electrode stress and limits calendar aging. Prolonged storage at 100 percent SOC should be avoided, especially at elevated temperature, because it accelerates electrolyte oxidation and capacity loss. Deep discharge below 20 percent SOC increases degradation rate and makes undervoltage more likely under load. SOC estimation with Coulomb counting can achieve approximately plus or minus 3 percent accuracy when current sensors are calibrated and capacity estimates are updated. For operational systems, SOC should be interpreted together with voltage, current, temperature, and measured capacity.""",
    "degradation_guide.txt": """Battery Degradation Guide

Section 1: Capacity Fade Mechanisms

Capacity fade in lithium-ion batteries results from several interacting electrochemical mechanisms. Solid electrolyte interphase growth, usually called SEI layer growth, is the primary cause of calendar aging. The SEI forms on the negative electrode and consumes cyclable lithium. A stable SEI protects the cell, but continued growth reduces available capacity and increases impedance. Lithium plating occurs when lithium deposits on the anode surface rather than intercalating into the graphite structure. It is most likely at low temperatures, high charge rates, or high state of charge. Plating causes capacity loss and may create internal short circuit risk. Electrolyte decomposition becomes significant above 60 C and produces gases, impedance growth, and loss of conductivity. Active material loss occurs during repeated cycling as electrode particles crack, lose electrical contact, or become mechanically isolated.

Section 2: Anomaly Detection Thresholds

Operational anomaly detection converts degradation knowledge into measurable thresholds. A capacity drop rate greater than 2 percent per cycle indicates accelerated aging and should trigger maintenance review. Rolling standard deviation of capacity above 0.05 Ah is an instability signal, especially when the battery had previously shown smooth capacity decline. Voltage efficiency below 0.92 suggests internal resistance increase, because the measured operating voltage is falling relative to the maximum voltage available in the cycle. Thermal stress above 10 C per cycle indicates a cooling system issue or abnormal heat generation. These thresholds should not be interpreted independently. A small voltage efficiency change with stable temperature may be normal, while voltage efficiency loss plus rising temperature and falling capacity indicates a stronger degradation pattern.

Section 3: Remaining Useful Life Estimation

Remaining useful life, or RUL, estimates how many cycles remain before a battery reaches a defined capacity threshold. Linear extrapolation from the last 10 cycles is simple and often provides about plus or minus 15 percent accuracy when degradation is nearly linear. For batteries past 50 percent capacity fade, an exponential fit can perform better, with approximately plus or minus 10 percent accuracy, because degradation may accelerate near end of life. The cycle counting method estimates remaining cycles to the 80 percent threshold by dividing remaining usable capacity by the average recent capacity drop rate. A practical formula is RUL = (current_capacity - 1.6) / avg_drop_rate for a 2 Ah cell with an 80 percent threshold at 1.6 Ah. The formula assumes avg_drop_rate is positive capacity loss per cycle.

Section 4: Early Warning Indicators

Early warning indicators often appear before a hard threshold is crossed. Capacity fade acceleration means the second derivative of capacity is greater than zero when capacity loss is expressed as a positive rate. A changing voltage curve shape, especially flattening or steepening of the discharge plateau, can indicate active material loss or increased resistance. Impedance rise is frequently correlated with capacity fade and can be tracked through Re and Rct measurements. Temperature rise during same-load discharge cycles is a warning that the cell is generating more internal heat for the same useful output. A battery with stable capacity but increasing temperature and impedance should still be considered at risk.

Section 5: Maintenance Recommendations

Maintenance should become more frequent as capacity fade approaches operational limits. Inspect the battery at 20 percent capacity fade, which corresponds to 1.6 Ah for a 2 Ah cell. Replace the battery at the 80 percent threshold when mission reliability matters, even if the cell can continue operating. Log all fault events for trend analysis, including voltage faults, overtemperature, rapid capacity drop, and impedance rise. A monthly capacity verification test is recommended for systems in storage or intermittent use. The verification test should record capacity, voltage curve shape, maximum temperature, and any deviation from the expected current profile.""",
    "nasa_test_procedures.txt": """NASA ARC Battery Test Procedures

Section 1: Test Setup

The NASA Ames Research Center battery aging dataset was generated using cylindrical 18650 lithium-ion cells with approximately 2 Ah rated capacity and 3.6 V nominal voltage. The cells were tested under controlled conditions to study degradation, capacity fade, impedance growth, and end-of-life behavior. Ambient temperatures included 4 C, 24 C, and 43 C, allowing researchers to observe cold, room temperature, and elevated-temperature cycling. The tests used a custom battery prognostics testbed at NASA Ames. The testbed measured voltage, current, temperature, capacity, and impedance-related variables over repeated charge, discharge, and impedance cycles. Each cycle file in the dataset records detailed sensor measurements for one operation, while the metadata file maps cycle files to battery identifiers, test type, ambient temperature, capacity, and impedance values.

Section 2: Charge Procedure

The charge procedure followed a controlled constant-current, constant-voltage pattern. In the constant-current phase, the battery was charged at 1.5 A until terminal voltage reached 4.2 V. This current is below a full 1C rate for a 2 Ah cell, reducing stress while still producing practical charge times. After reaching 4.2 V, the charger entered the constant-voltage phase and held the cell at 4.2 V until current dropped below 20 mA. The taper current criterion ensured that the cell was near full charge before the next discharge test. A rest period of 1 hour was applied between charge and discharge so voltage relaxation and thermal stabilization could occur.

Section 3: Discharge Procedure

The discharge procedure used constant-current discharge at 2 A. This load corresponds to approximately 1C for a 2 Ah cell. Discharge continued until the cell reached the cutoff voltage of 2.7 V. Capacity was measured as ampere-hours delivered to cutoff, making it the primary health metric for cycle aging. The discharge files include measured voltage, measured current, measured temperature, load current, load voltage, and time. A rest period of 1 hour followed discharge. This rest interval reduced carryover effects between cycles and allowed the testbed to observe recovery behavior.

Section 4: Impedance Measurement

Impedance measurements were performed using electrochemical impedance spectroscopy at 1 kHz. The dataset reports Re, the electrolyte resistance, and Rct, the charge transfer resistance. These variables help distinguish capacity loss from resistance-related performance degradation. Impedance was measured periodically, approximately every 5 cycles, to track impedance growth as batteries aged. Rising Re can indicate electrolyte degradation or contact issues, while rising Rct can indicate electrode interface degradation and slower charge transfer kinetics.

Section 5: End of Life Criteria

The test was stopped when capacity fell below 1.4 Ah, which is 70 percent of the 2 Ah rated capacity. Depending on temperature and cell condition, end of life was typically reached between 100 and 200 cycles. Batteries B0005 through B0007 were tested at 24 C and reached approximately 168 cycles to end of life. Batteries B0029 through B0032 were tested at 43 C and reached roughly 40 cycles to end of life, demonstrating accelerated degradation under elevated temperature. The NASA dataset is therefore useful for modeling capacity fade, anomaly detection, and remaining useful life under multiple stress conditions.""",
    "battery_failure_modes.txt": """Battery Failure Mode Analysis

Section 1: Lithium Plating

Lithium plating occurs when metallic lithium deposits on the anode surface instead of intercalating into the anode material. It is most common at low temperature below 10 C or at high charge rates above 1C. The risk increases when the cell is near full state of charge because the anode has less available intercalation capacity. A detection signature is a voltage dip during rest after charge, sometimes accompanied by abnormal capacity loss in the next discharge. The impact includes permanent capacity loss, increased impedance, and internal short circuit risk if plated lithium forms dendritic structures. Prevention requires temperature-compensated charging, reduced current in cold conditions, and avoiding repeated fast charging.

Section 2: Electrolyte Decomposition

Electrolyte decomposition is accelerated above 60 C or below -20 C, where chemical stability is reduced. It can also be promoted by overvoltage charging and repeated high-temperature operation. A common signature is impedance rise without proportional capacity fade. In this pattern, the cell may still deliver reasonable capacity at low load but performs poorly under high current because internal resistance has increased. Detection requires monitoring Re and Rct values over cycles. Rising electrolyte resistance suggests conductivity loss or degraded electrolyte pathways, while rising charge transfer resistance suggests electrode interface deterioration. Once electrolyte decomposition begins, it is typically irreversible.

Section 3: Separator Degradation

Separator degradation is caused by mechanical stress, manufacturing defects, dendrite growth, or thermal events. The separator prevents direct contact between electrodes while allowing ion transport. Damage to this layer can create internal short circuit risk. Detection signatures include sudden voltage collapse, unexpected self-discharge, and rapid temperature spike during otherwise normal operation. This is a critical fault because it may progress quickly to thermal runaway. A battery suspected of separator degradation should be disconnected, isolated, and replaced immediately. It should not be returned to service after a simple recharge.

Section 4: Calendar vs Cycle Aging

Calendar aging is capacity loss during storage or rest. At room temperature and 50 percent state of charge, calendar aging may proceed at approximately 2 to 4 percent per year. Higher storage temperature and high SOC accelerate this loss. Cycle aging is capacity loss per charge-discharge cycle. Under optimal conditions, cycle aging may proceed at roughly 0.05 to 0.1 percent per cycle, but high temperature, high current, and deep discharge increase the rate. Combined aging is non-linear because storage conditions influence how the battery responds to later cycling. The NASA dataset captures cycle aging primarily because batteries were repeatedly charged, discharged, and periodically measured until degradation was apparent.

Section 5: Sensor-Based Early Detection

Sensor patterns can provide early evidence of failure. In voltage data, a flat discharge curve that becomes steeper indicates active material loss or rising resistance. In current data, reduced efficiency or abnormal current response suggests increased internal resistance or control problems. In temperature data, a rise during a normal load indicates increased heat generation and possible thermal runaway risk if cooling is inadequate. In capacity data, a sudden step down can indicate a lithium plating event, measurement fault, or internal damage. The strongest failure predictions usually come from combinations: capacity step down plus voltage sag, impedance rise plus thermal stress, or temperature spike plus voltage collapse.""",
}


def count_words(text: str) -> int:
    return len(text.split())


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    total_words = 0
    for filename, content in DOCUMENTS.items():
        output_path = DOCS_DIR / filename
        output_path.write_text(content, encoding="utf-8")
        word_count = count_words(content)
        total_words += word_count
        print(f"{filename}: {word_count} words")

    print(f"Total word count: {total_words} words")
    print(f"Confirmed all files saved to {DOCS_DIR}")
    print("Files in data/docs:")
    for path in sorted(DOCS_DIR.iterdir()):
        if path.is_file():
            print(f"- {path.name}")


if __name__ == "__main__":
    main()
