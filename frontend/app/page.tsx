"use client";

import { useState } from "react";
import useSWR, { mutate } from "swr";
import {
  Flower2,
  BarChart3,
  Brain,
  Database,
  TrendingUp,
  Layers,
  Activity,
  Target,
} from "lucide-react";
import {
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  BarChart,
  Bar,
  Cell,
  Legend,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  Radar,
} from "recharts";

const fetcher = (url: string) => fetch(url).then((res) => res.json());

interface PredictionResult {
  predicted_class: string;
  predicted_class_id: number;
  probabilities: Record<string, number>;
  confidence: number;
}

interface SpeciesStats {
  species: string;
  count: number;
  avg_sepal_length: number;
  avg_sepal_width: number;
  avg_petal_length: number;
  avg_petal_width: number;
}

interface ModelMetrics {
  accuracy: number;
  cross_val_mean: number;
  cross_val_std: number;
}

interface FeatureImportance {
  feature: string;
  importance: number;
}

interface ScatterDataPoint {
  sepal_length: number;
  sepal_width: number;
  petal_length: number;
  petal_width: number;
  species: string;
  color: string;
}

const SPECIES_COLORS: Record<string, string> = {
  setosa: "#ef4444",
  versicolor: "#22c55e",
  virginica: "#3b82f6",
};

export default function IrisPredictionApp() {
  const [formData, setFormData] = useState({
    sepal_length: 5.1,
    sepal_width: 3.5,
    petal_length: 1.4,
    petal_width: 0.2,
  });
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [activeTab, setActiveTab] = useState<"predict" | "visualize" | "data">(
    "predict"
  );

  const { data: summary } = useSWR<{
    species_statistics: SpeciesStats[];
    ranges: Record<string, { min: number; max: number }>;
  }>("/api/data/summary", fetcher);

  const { data: metrics } = useSWR<ModelMetrics>("/api/model/metrics", fetcher);

  const { data: featureImportance } = useSWR<{
    feature_importance: FeatureImportance[];
  }>("/api/model/feature-importance", fetcher);

  const { data: scatterData } = useSWR<{ scatter_data: ScatterDataPoint[] }>(
    "/api/visualizations/scatter",
    fetcher
  );

  const { data: predictionHistory } = useSWR<{
    predictions: Array<{
      id: number;
      sepal_length: number;
      sepal_width: number;
      petal_length: number;
      petal_width: number;
      predicted_species: string;
      confidence: number;
    }>;
  }>("/api/predictions/history", fetcher);

  const handlePredict = async () => {
    setIsLoading(true);
    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(formData),
      });
      const result = await response.json();
      setPrediction(result);
      mutate("/api/predictions/history");
    } catch (error) {
      console.error("Prediction failed:", error);
    }
    setIsLoading(false);
  };

  const handleInputChange = (field: keyof typeof formData, value: string) => {
    setFormData((prev) => ({ ...prev, [field]: parseFloat(value) || 0 }));
  };

  // Prepare radar chart data for species comparison
  const radarData =
    summary?.species_statistics?.map((s) => ({
      species: s.species,
      "Sepal Length": s.avg_sepal_length,
      "Sepal Width": s.avg_sepal_width,
      "Petal Length": s.avg_petal_length,
      "Petal Width": s.avg_petal_width,
    })) || [];

  return (
    <div className="min-h-screen bg-[var(--background)]">
      {/* Header */}
      <header className="border-b border-[var(--border)] bg-[var(--card)]">
        <div className="max-w-7xl mx-auto px-4 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-lg bg-[var(--accent)]">
              <Flower2 className="w-6 h-6 text-[var(--primary)]" />
            </div>
            <div>
              <h1 className="text-xl font-bold text-[var(--foreground)]">
                Iris Flower Prediction
              </h1>
              <p className="text-sm text-[var(--muted-foreground)]">
                ML-powered species classification
              </p>
            </div>
          </div>
          {metrics && (
            <div className="flex items-center gap-4">
              <div className="text-right">
                <p className="text-sm text-[var(--muted-foreground)]">
                  Model Accuracy
                </p>
                <p className="text-lg font-bold text-[var(--primary)]">
                  {metrics.accuracy}%
                </p>
              </div>
              <div className="text-right">
                <p className="text-sm text-[var(--muted-foreground)]">
                  Cross-Val Score
                </p>
                <p className="text-lg font-bold text-[var(--foreground)]">
                  {metrics.cross_val_mean}% ± {metrics.cross_val_std}%
                </p>
              </div>
            </div>
          )}
        </div>
      </header>

      {/* Tabs */}
      <div className="border-b border-[var(--border)] bg-[var(--card)]">
        <div className="max-w-7xl mx-auto px-4">
          <nav className="flex gap-1">
            {[
              { id: "predict", label: "Predict", icon: Target },
              { id: "visualize", label: "Visualizations", icon: BarChart3 },
              { id: "data", label: "Data Explorer", icon: Database },
            ].map((tab) => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id as typeof activeTab)}
                className={`flex items-center gap-2 px-4 py-3 text-sm font-medium border-b-2 transition-colors ${
                  activeTab === tab.id
                    ? "border-[var(--primary)] text-[var(--primary)]"
                    : "border-transparent text-[var(--muted-foreground)] hover:text-[var(--foreground)]"
                }`}
              >
                <tab.icon className="w-4 h-4" />
                {tab.label}
              </button>
            ))}
          </nav>
        </div>
      </div>

      <main className="max-w-7xl mx-auto px-4 py-6">
        {/* Predict Tab */}
        {activeTab === "predict" && (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            {/* Prediction Form */}
            <div className="lg:col-span-1">
              <div className="card">
                <div className="flex items-center gap-2 mb-4">
                  <Brain className="w-5 h-5 text-[var(--primary)]" />
                  <h2 className="text-lg font-semibold">
                    Enter Measurements (cm)
                  </h2>
                </div>
                <div className="space-y-4">
                  {[
                    { key: "sepal_length", label: "Sepal Length" },
                    { key: "sepal_width", label: "Sepal Width" },
                    { key: "petal_length", label: "Petal Length" },
                    { key: "petal_width", label: "Petal Width" },
                  ].map((field) => (
                    <div key={field.key}>
                      <label className="label">{field.label}</label>
                      <input
                        type="number"
                        step="0.1"
                        className="input"
                        value={formData[field.key as keyof typeof formData]}
                        onChange={(e) =>
                          handleInputChange(
                            field.key as keyof typeof formData,
                            e.target.value
                          )
                        }
                      />
                      {summary?.ranges && (
                        <p className="text-xs text-[var(--muted-foreground)] mt-1">
                          Range:{" "}
                          {
                            summary.ranges[field.key as keyof typeof summary.ranges]
                              ?.min
                          }{" "}
                          -{" "}
                          {
                            summary.ranges[field.key as keyof typeof summary.ranges]
                              ?.max
                          }
                        </p>
                      )}
                    </div>
                  ))}
                  <button
                    onClick={handlePredict}
                    disabled={isLoading}
                    className="btn btn-primary w-full mt-4"
                  >
                    {isLoading ? "Predicting..." : "Predict Species"}
                  </button>
                </div>
              </div>

              {/* Prediction Result */}
              {prediction && (
                <div className="card mt-4">
                  <h3 className="text-lg font-semibold mb-4">
                    Prediction Result
                  </h3>
                  <div className="text-center mb-4">
                    <span
                      className={`badge badge-${prediction.predicted_class} text-lg px-4 py-2`}
                    >
                      {prediction.predicted_class.charAt(0).toUpperCase() +
                        prediction.predicted_class.slice(1)}
                    </span>
                    <p className="text-sm text-[var(--muted-foreground)] mt-2">
                      Confidence: {(prediction.confidence * 100).toFixed(1)}%
                    </p>
                  </div>
                  <div className="space-y-2">
                    {Object.entries(prediction.probabilities).map(
                      ([species, prob]) => (
                        <div key={species}>
                          <div className="flex justify-between text-sm mb-1">
                            <span className="capitalize">{species}</span>
                            <span>{(prob * 100).toFixed(1)}%</span>
                          </div>
                          <div className="h-2 bg-[var(--secondary)] rounded-full overflow-hidden">
                            <div
                              className="h-full rounded-full transition-all duration-500"
                              style={{
                                width: `${prob * 100}%`,
                                backgroundColor: SPECIES_COLORS[species],
                              }}
                            />
                          </div>
                        </div>
                      )
                    )}
                  </div>
                </div>
              )}
            </div>

            {/* Feature Importance & Recent Predictions */}
            <div className="lg:col-span-2 space-y-6">
              {/* Feature Importance */}
              <div className="card">
                <div className="flex items-center gap-2 mb-4">
                  <TrendingUp className="w-5 h-5 text-[var(--primary)]" />
                  <h2 className="text-lg font-semibold">Feature Importance</h2>
                </div>
                {featureImportance && (
                  <ResponsiveContainer width="100%" height={200}>
                    <BarChart
                      data={featureImportance.feature_importance}
                      layout="vertical"
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis type="number" domain={[0, 1]} />
                      <YAxis
                        dataKey="feature"
                        type="category"
                        width={100}
                        tick={{ fontSize: 12 }}
                      />
                      <Tooltip
                        formatter={(value: number) =>
                          `${(value * 100).toFixed(1)}%`
                        }
                      />
                      <Bar dataKey="importance" fill="var(--primary)">
                        {featureImportance.feature_importance.map(
                          (_, index) => (
                            <Cell
                              key={`cell-${index}`}
                              fill={`hsl(${160 - index * 20}, 70%, ${40 + index * 5}%)`}
                            />
                          )
                        )}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                )}
              </div>

              {/* Recent Predictions */}
              <div className="card">
                <div className="flex items-center gap-2 mb-4">
                  <Activity className="w-5 h-5 text-[var(--primary)]" />
                  <h2 className="text-lg font-semibold">Recent Predictions</h2>
                </div>
                {predictionHistory?.predictions &&
                predictionHistory.predictions.length > 0 ? (
                  <div className="overflow-x-auto">
                    <table className="w-full text-sm">
                      <thead>
                        <tr className="border-b border-[var(--border)]">
                          <th className="text-left py-2 font-medium text-[var(--muted-foreground)]">
                            SL
                          </th>
                          <th className="text-left py-2 font-medium text-[var(--muted-foreground)]">
                            SW
                          </th>
                          <th className="text-left py-2 font-medium text-[var(--muted-foreground)]">
                            PL
                          </th>
                          <th className="text-left py-2 font-medium text-[var(--muted-foreground)]">
                            PW
                          </th>
                          <th className="text-left py-2 font-medium text-[var(--muted-foreground)]">
                            Species
                          </th>
                          <th className="text-left py-2 font-medium text-[var(--muted-foreground)]">
                            Conf.
                          </th>
                        </tr>
                      </thead>
                      <tbody>
                        {predictionHistory.predictions
                          .slice(0, 5)
                          .map((pred) => (
                            <tr
                              key={pred.id}
                              className="border-b border-[var(--border)]"
                            >
                              <td className="py-2">{pred.sepal_length}</td>
                              <td className="py-2">{pred.sepal_width}</td>
                              <td className="py-2">{pred.petal_length}</td>
                              <td className="py-2">{pred.petal_width}</td>
                              <td className="py-2">
                                <span
                                  className={`badge badge-${pred.predicted_species}`}
                                >
                                  {pred.predicted_species}
                                </span>
                              </td>
                              <td className="py-2">
                                {(pred.confidence * 100).toFixed(0)}%
                              </td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p className="text-[var(--muted-foreground)] text-center py-4">
                    No predictions yet. Make your first prediction!
                  </p>
                )}
              </div>
            </div>
          </div>
        )}

        {/* Visualizations Tab */}
        {activeTab === "visualize" && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Scatter Plot */}
            <div className="card">
              <div className="flex items-center gap-2 mb-4">
                <Layers className="w-5 h-5 text-[var(--primary)]" />
                <h2 className="text-lg font-semibold">
                  Sepal Dimensions by Species
                </h2>
              </div>
              {scatterData && (
                <ResponsiveContainer width="100%" height={350}>
                  <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis
                      type="number"
                      dataKey="sepal_length"
                      name="Sepal Length"
                      unit=" cm"
                      domain={["auto", "auto"]}
                    />
                    <YAxis
                      type="number"
                      dataKey="sepal_width"
                      name="Sepal Width"
                      unit=" cm"
                      domain={["auto", "auto"]}
                    />
                    <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                    <Legend />
                    {["setosa", "versicolor", "virginica"].map((species) => (
                      <Scatter
                        key={species}
                        name={species.charAt(0).toUpperCase() + species.slice(1)}
                        data={scatterData.scatter_data.filter(
                          (d) => d.species === species
                        )}
                        fill={SPECIES_COLORS[species]}
                      />
                    ))}
                  </ScatterChart>
                </ResponsiveContainer>
              )}
            </div>

            {/* Petal Scatter Plot */}
            <div className="card">
              <div className="flex items-center gap-2 mb-4">
                <Layers className="w-5 h-5 text-[var(--primary)]" />
                <h2 className="text-lg font-semibold">
                  Petal Dimensions by Species
                </h2>
              </div>
              {scatterData && (
                <ResponsiveContainer width="100%" height={350}>
                  <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis
                      type="number"
                      dataKey="petal_length"
                      name="Petal Length"
                      unit=" cm"
                      domain={["auto", "auto"]}
                    />
                    <YAxis
                      type="number"
                      dataKey="petal_width"
                      name="Petal Width"
                      unit=" cm"
                      domain={["auto", "auto"]}
                    />
                    <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                    <Legend />
                    {["setosa", "versicolor", "virginica"].map((species) => (
                      <Scatter
                        key={species}
                        name={species.charAt(0).toUpperCase() + species.slice(1)}
                        data={scatterData.scatter_data.filter(
                          (d) => d.species === species
                        )}
                        fill={SPECIES_COLORS[species]}
                      />
                    ))}
                  </ScatterChart>
                </ResponsiveContainer>
              )}
            </div>

            {/* Radar Chart for Species Comparison */}
            <div className="card lg:col-span-2">
              <div className="flex items-center gap-2 mb-4">
                <BarChart3 className="w-5 h-5 text-[var(--primary)]" />
                <h2 className="text-lg font-semibold">
                  Species Feature Comparison
                </h2>
              </div>
              <ResponsiveContainer width="100%" height={400}>
                <RadarChart data={radarData}>
                  <PolarGrid stroke="#e2e8f0" />
                  <PolarAngleAxis dataKey="species" tick={{ fontSize: 14 }} />
                  <PolarRadiusAxis angle={30} domain={[0, 8]} />
                  <Radar
                    name="Sepal Length"
                    dataKey="Sepal Length"
                    stroke="#ef4444"
                    fill="#ef4444"
                    fillOpacity={0.3}
                  />
                  <Radar
                    name="Sepal Width"
                    dataKey="Sepal Width"
                    stroke="#f59e0b"
                    fill="#f59e0b"
                    fillOpacity={0.3}
                  />
                  <Radar
                    name="Petal Length"
                    dataKey="Petal Length"
                    stroke="#22c55e"
                    fill="#22c55e"
                    fillOpacity={0.3}
                  />
                  <Radar
                    name="Petal Width"
                    dataKey="Petal Width"
                    stroke="#3b82f6"
                    fill="#3b82f6"
                    fillOpacity={0.3}
                  />
                  <Legend />
                </RadarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}

        {/* Data Explorer Tab */}
        {activeTab === "data" && (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            {/* Species Statistics */}
            <div className="lg:col-span-3">
              <div className="card">
                <div className="flex items-center gap-2 mb-4">
                  <Database className="w-5 h-5 text-[var(--primary)]" />
                  <h2 className="text-lg font-semibold">
                    Species Statistics (SQL Query Results)
                  </h2>
                </div>
                {summary?.species_statistics && (
                  <div className="overflow-x-auto">
                    <table className="w-full text-sm">
                      <thead>
                        <tr className="border-b border-[var(--border)]">
                          <th className="text-left py-3 font-medium text-[var(--muted-foreground)]">
                            Species
                          </th>
                          <th className="text-left py-3 font-medium text-[var(--muted-foreground)]">
                            Count
                          </th>
                          <th className="text-left py-3 font-medium text-[var(--muted-foreground)]">
                            Avg Sepal Length
                          </th>
                          <th className="text-left py-3 font-medium text-[var(--muted-foreground)]">
                            Avg Sepal Width
                          </th>
                          <th className="text-left py-3 font-medium text-[var(--muted-foreground)]">
                            Avg Petal Length
                          </th>
                          <th className="text-left py-3 font-medium text-[var(--muted-foreground)]">
                            Avg Petal Width
                          </th>
                        </tr>
                      </thead>
                      <tbody>
                        {summary.species_statistics.map((stat) => (
                          <tr
                            key={stat.species}
                            className="border-b border-[var(--border)]"
                          >
                            <td className="py-3">
                              <span className={`badge badge-${stat.species}`}>
                                {stat.species.charAt(0).toUpperCase() +
                                  stat.species.slice(1)}
                              </span>
                            </td>
                            <td className="py-3 font-medium">{stat.count}</td>
                            <td className="py-3">{stat.avg_sepal_length} cm</td>
                            <td className="py-3">{stat.avg_sepal_width} cm</td>
                            <td className="py-3">{stat.avg_petal_length} cm</td>
                            <td className="py-3">{stat.avg_petal_width} cm</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>

            {/* Feature Ranges */}
            <div className="lg:col-span-3">
              <div className="card">
                <h2 className="text-lg font-semibold mb-4">Feature Ranges</h2>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                  {summary?.ranges &&
                    Object.entries(summary.ranges).map(([feature, range]) => (
                      <div
                        key={feature}
                        className="p-4 bg-[var(--secondary)] rounded-lg"
                      >
                        <p className="text-sm text-[var(--muted-foreground)] capitalize">
                          {feature.replace("_", " ")}
                        </p>
                        <p className="text-lg font-semibold">
                          {range.min} - {range.max} cm
                        </p>
                      </div>
                    ))}
                </div>
              </div>
            </div>

            {/* Model Info */}
            <div className="lg:col-span-3">
              <div className="card bg-gradient-to-r from-[var(--accent)] to-[var(--card)]">
                <h2 className="text-lg font-semibold mb-4">Model Information</h2>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                  <div className="p-4 bg-[var(--card)] rounded-lg border border-[var(--border)]">
                    <p className="text-sm text-[var(--muted-foreground)]">
                      Algorithm
                    </p>
                    <p className="text-lg font-semibold">Random Forest</p>
                  </div>
                  <div className="p-4 bg-[var(--card)] rounded-lg border border-[var(--border)]">
                    <p className="text-sm text-[var(--muted-foreground)]">
                      Estimators
                    </p>
                    <p className="text-lg font-semibold">100 Trees</p>
                  </div>
                  <div className="p-4 bg-[var(--card)] rounded-lg border border-[var(--border)]">
                    <p className="text-sm text-[var(--muted-foreground)]">
                      Training Samples
                    </p>
                    <p className="text-lg font-semibold">120 (80%)</p>
                  </div>
                  <div className="p-4 bg-[var(--card)] rounded-lg border border-[var(--border)]">
                    <p className="text-sm text-[var(--muted-foreground)]">
                      Test Samples
                    </p>
                    <p className="text-lg font-semibold">30 (20%)</p>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
