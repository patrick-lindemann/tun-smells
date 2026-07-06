### Datenaufbereitung BME688
#### CSV (alle Messungen einer Messreihe kombiniert)
- bmerawdata und bmelabelinfo Dateien, die da Sensorboard für jede Messung/ab Zeitpunkt des Labelns erstellt, wurden zugeordnet und zu CSV verarbeitet. Dafür genutzt: vibe-code webapp
- Kombinierte CSV wurde erstellt aus den CSVs, die je eine Messung abbilden. Je nach Klasse unterschiedlich viele Messungen von verschiedenen Tagen (außer neutrale Luft, da nur eine Messung)
- Erklärung zu ausgewählten Spalten:
	- sensor_index: 0-7 entspricht den 8 Sensoren auf dem Sensorboard
	- sensor_id: Identifiziert auch nur den Sensor?
	- resistance_gassensor: Der Messwert, mit dem ich trainieren möchte
	- heater_profile_step_index: Heizschritte von 0-9, an denen je ein Datenpunkt generiert wird. 10 steps ergeben einen Scanning-Cycle
	- scanning_cycle_index: Vermutung: Da kontinuierlich gemessen wird, wird dieser nicht hochgezählt, da Scanning-Cycle 1, praktisch nie aufhört
	- heater_profile: Nachträglich jedem Datenpunkt zugeordnet. Die Sensoren laufen immer paarweise mit einem heater_profile, dass über den Ablauf der Heizschritte bestimmt. Also 8 Sensoren, 4 Heizprofile
	- label_name: Das Label, dass ich bei den Messungen per Bosch Smartphone-App zugeordnet habe
	- target: Vereinheitlichtes Label für das Training
#### Problem
- Erstellen von Datensätzen, die von scikit learn Modellen für ML-Klasifikation in Jupyter Notebooks genutzt werden können
- Nach meinem aktuellen Verständnis: Aufteilung nach Heater Profiles, Erstellung von Feature-Vektoren, die je einen Scanning-Cycle enthalten (Fingerprint des Geruchs). Weiter nach Sensor unterteilen?
- Ist es überhaupt sinnvoll, die Daten in einer Datei zusammenzufassen?

#### Notebook
- Mit Gemini gemacht, bei Zelle 3  aber auf keinen grünen Zweig gekommen
