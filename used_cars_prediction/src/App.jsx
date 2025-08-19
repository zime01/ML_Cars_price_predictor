import { useState } from "react";

export default function App() {
  const [mileage, setMileage] = useState("");
  const [year, setYear] = useState("");
  const [brand, setBrand] = useState("");
  const [model, setModel] = useState("");
  const [fuelType, setFuelType] = useState("");
  const [engine_size, setEngineSize] = useState("");
  const [engine_hp, setEngineHP] = useState("");
  const [transmission, setTransmission] = useState("");
  const [extColor, setExtColor] = useState("");
  const [intColor, setIntColor] = useState("");
  const [accidents, setAccidents] = useState("");

  const formData = {
    brand: brand,
    model: model,
    model_year: year,
    milage: mileage.replace(/\D/g, ""),
    fuel_type: fuelType,
    engine_size: engine_size.toString(),
    engine_hp: engine_hp,
    transmission: transmission,
    ext_col: extColor,
    int_col: intColor,
    accident: accidents,
    clean_title: "Clean",
  };
  async function handleSubmit(e) {
    e.preventDefault();
    try {
      const res = await fetch("http://127.0.0.1:5000/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(formData),
      });

      if (!res.ok) {
        throw new Error("Odgovor s mreze nije uredu");
      }
      const result = await res.json();
      alert(
        `Predicted price: $${parseFloat(result.predicted_price).toFixed(2)}`
      );
    } catch (error) {
      alert("Error predicting price, " + error);
    }

    console.log(formData);
  }

  async function handleRetrain() {
    try {
      const res = await fetch("http://127.0.0.1:5000/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
      });

      const result = await res.json();

      if (!res.ok) {
        throw new Error(result.message || "Retraining failed");
      }

      console.log(result);
      alert(
        `${result.message}! : MSE:${result.mse} : RMSE:${result.rmse} : MAE:${result.mae} : R2:${result.r2}  samples_used:${result.samples_used}`
      );
    } catch (error) {
      console.error("Retrain error", error);
      alert(`Error retraining model: , ${error.message}`);
    }
  }

  async function handleKlasifikacija() {
    try {
      const res = await fetch("http://127.0.0.1:5000/train_classifier", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
      });

      const result = await res.json();

      if (!res.ok) {
        throw new Error(result.message || "training classifier failed");
      }

      console.log(result);
      alert(
        `${result.message}! : accuracy:${result.accuracy} :  samples_used:${result.samples_used} : `
      );
    } catch (error) {
      console.error("train error", error);
      alert(`Error training model klasifikacija: , ${error.message}`);
    }
  }

  return (
    <div className="max-w-[50rem] my-0 mx-auto">
      <div className="h-[3rem] bg-blue-950 mt-[2rem]">
        <p className="text-white flex justify-center items-center text-2xl p-2">
          Predict Car Price
        </p>
      </div>
      <div>
        <form onSubmit={handleSubmit}>
          <input
            type="text"
            placeholder="Mileage"
            value={mileage}
            onChange={(e) => setMileage(e.target.value)}
            className="p-2 w-[100%] focus:outline-none border-2 border-blue-950 mt-2"
          />
          <input
            type="text"
            placeholder="Year"
            value={year}
            onChange={(e) => setYear(e.target.value)}
            className="p-2 w-[100%] focus:outline-none border-2 border-blue-950 mt-2"
          />
          <input
            type="text"
            placeholder="Brand"
            value={brand}
            onChange={(e) => setBrand(e.target.value)}
            className="p-2 w-[100%] focus:outline-none border-2 border-blue-950 mt-2"
          />
          <input
            type="text"
            placeholder="Model"
            value={model}
            onChange={(e) => setModel(e.target.value)}
            className="p-2 w-[100%] focus:outline-none border-2 border-blue-950 mt-2"
          />
          <input
            type="text"
            placeholder="Fuel Type"
            value={fuelType}
            onChange={(e) => setFuelType(e.target.value)}
            className="p-2 w-[100%] focus:outline-none border-2 border-blue-950 mt-2"
          />
          <input
            type="text"
            placeholder="Engine size"
            value={engine_size}
            onChange={(e) => setEngineSize(e.target.value)}
            className="p-2 w-[100%] focus:outline-none border-2 border-blue-950 mt-2"
          />
          {/* <input
            type="text"
            placeholder="Engine HP"
            value={engine_hp}
            onChange={(e) => setEngineHP(e.target.value)}
            className="p-2 w-[100%] focus:outline-none border-2 border-blue-950 mt-2"
          /> */}
          <input
            type="text"
            placeholder="Transmission"
            value={transmission}
            onChange={(e) => setTransmission(e.target.value)}
            className="p-2 w-[100%] focus:outline-none border-2 border-blue-950 mt-2"
          />
          <input
            type="text"
            placeholder="Exterior Color"
            value={extColor}
            onChange={(e) => setExtColor(e.target.value)}
            className="p-2 w-[100%] focus:outline-none border-2 border-blue-950 mt-2"
          />
          <input
            type="text"
            placeholder="Interior Color"
            value={intColor}
            onChange={(e) => setIntColor(e.target.value)}
            className="p-2 w-[100%] focus:outline-none border-2 border-blue-950 mt-2"
          />
          <input
            type="text"
            placeholder="Accidents"
            value={accidents}
            onChange={(e) => setAccidents(e.target.value)}
            className="p-2 w-[100%] focus:outline-none border-2 border-blue-950 mt-2"
          />
          <div className="flex justify-start items-center">
            <button className="bg-blue-950 text-white py-3 px-6 mt-2 ">
              Predict price
            </button>
          </div>
        </form>
        <div className="flex justify-start items-center">
          <button
            onClick={handleRetrain}
            className="bg-blue-950 text-white py-3 px-6 mt-2 "
          >
            Retrain Agent
          </button>
        </div>
        <div className="flex justify-start items-center">
          <button
            onClick={handleKlasifikacija}
            className="bg-blue-950 text-white py-3 px-6 mt-2 "
          >
            Klasifikacija
          </button>
        </div>
      </div>
    </div>
  );
}
