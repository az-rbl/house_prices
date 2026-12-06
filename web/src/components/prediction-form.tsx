"use client";

import * as React from "react";
import {
  CheckCircle2,
  Home,
  Loader2,
  RotateCcw,
  Sparkles,
  TrendingUp,
  XCircle,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Progress } from "@/components/ui/progress";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import {
  BUY_PRESET,
  COUNTRIES,
  COUNTRY_CITIES,
  DEFAULT_INPUT,
  FURNISHING_STATUSES,
  NO_BUY_PRESET,
  PROPERTY_TYPES,
} from "@/lib/house-schema";
import type {
  PredictionInput,
  PredictionResult,
} from "@/lib/predict-worker";

type NumericField = {
  [K in keyof PredictionInput]: PredictionInput[K] extends number ? K : never;
}[keyof PredictionInput];

export function PredictionForm() {
  const [form, setForm] = React.useState<PredictionInput>(DEFAULT_INPUT);
  const [loading, setLoading] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const [result, setResult] = React.useState<PredictionResult | null>(null);

  const cities = COUNTRY_CITIES[form.country] ?? [];

  const updateNumber = (field: NumericField, raw: string) => {
    const parsed = raw === "" ? 0 : Number(raw);
    setForm((prev) => ({
      ...prev,
      [field]: Number.isFinite(parsed) ? parsed : prev[field],
    }));
  };

  const handleCountryChange = (country: string | null) => {
    if (!country) return;
    const nextCities = COUNTRY_CITIES[country] ?? [];
    setForm((prev) => ({
      ...prev,
      country,
      city: nextCities.includes(prev.city) ? prev.city : nextCities[0] ?? "",
    }));
  };

  const applyPreset = (preset: PredictionInput) => {
    setForm(preset);
    setResult(null);
    setError(null);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(form),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "Prediction request failed");
      }
      setResult(data as PredictionResult);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unexpected error");
    } finally {
      setLoading(false);
    }
  };

  const probabilityPct = result ? Math.round(result.probability * 1000) / 10 : 0;
  const isBuy = result?.decision === 1;

  return (
    <form onSubmit={handleSubmit} className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={() => applyPreset(BUY_PRESET)}
          >
            <Sparkles className="mr-1.5 h-3.5 w-3.5 text-emerald-600" />
            Load Buy Example
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={() => applyPreset(NO_BUY_PRESET)}
          >
            <RotateCcw className="mr-1.5 h-3.5 w-3.5 text-rose-600" />
            Load No Buy Example
          </Button>
        </div>
        <Badge variant="secondary" className="font-mono text-xs">
          Model: Keras MLP (81 features)
        </Badge>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <div className="space-y-6 lg:col-span-2">
          {/* Location & Property Type */}
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-lg">
                <Home className="h-4 w-4 text-primary" />
                Location &amp; Property Type
              </CardTitle>
              <CardDescription>
                Select the market location, property category, and furnishing
                level.
              </CardDescription>
            </CardHeader>
            <CardContent className="grid gap-4 sm:grid-cols-2">
              <div className="space-y-2">
                <Label htmlFor="country">Country</Label>
                <Select
                  value={form.country}
                  onValueChange={handleCountryChange}
                >
                  <SelectTrigger id="country" className="w-full">
                    <SelectValue placeholder="Select country" />
                  </SelectTrigger>
                  <SelectContent>
                    {COUNTRIES.map((c) => (
                      <SelectItem key={c} value={c}>
                        {c}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-2">
                <Label htmlFor="city">City</Label>
                <Select
                  value={form.city}
                  onValueChange={(city) => {
                    if (city) setForm((prev) => ({ ...prev, city }));
                  }}
                >
                  <SelectTrigger id="city" className="w-full">
                    <SelectValue placeholder="Select city" />
                  </SelectTrigger>
                  <SelectContent>
                    {cities.map((c) => (
                      <SelectItem key={c} value={c}>
                        {c}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-2">
                <Label htmlFor="property_type">Property Type</Label>
                <Select
                  value={form.property_type}
                  onValueChange={(property_type) => {
                    if (property_type)
                      setForm((prev) => ({ ...prev, property_type }));
                  }}
                >
                  <SelectTrigger id="property_type" className="w-full">
                    <SelectValue placeholder="Select type" />
                  </SelectTrigger>
                  <SelectContent>
                    {PROPERTY_TYPES.map((t) => (
                      <SelectItem key={t} value={t}>
                        {t}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-2">
                <Label htmlFor="furnishing_status">Furnishing Status</Label>
                <Select
                  value={form.furnishing_status}
                  onValueChange={(furnishing_status) => {
                    if (furnishing_status)
                      setForm((prev) => ({ ...prev, furnishing_status }));
                  }}
                >
                  <SelectTrigger id="furnishing_status" className="w-full">
                    <SelectValue placeholder="Select furnishing" />
                  </SelectTrigger>
                  <SelectContent>
                    {FURNISHING_STATUSES.map((f) => (
                      <SelectItem key={f} value={f}>
                        {f}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            </CardContent>
          </Card>

          {/* Property Specifications */}
          <Card>
            <CardHeader>
              <CardTitle className="text-lg">Property Specifications</CardTitle>
              <CardDescription>
                Physical attributes, condition, and risk indicators.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-5">
              <div className="grid gap-4 sm:grid-cols-3">
                <div className="space-y-2">
                  <Label htmlFor="property_size_sqft">Size (sq ft)</Label>
                  <Input
                    id="property_size_sqft"
                    type="number"
                    min={100}
                    max={20000}
                    value={form.property_size_sqft}
                    onChange={(e) =>
                      updateNumber("property_size_sqft", e.target.value)
                    }
                    required
                  />
                </div>
                <div className="space-y-2">
                  <Label htmlFor="constructed_year">Constructed Year</Label>
                  <Input
                    id="constructed_year"
                    type="number"
                    min={1900}
                    max={2026}
                    value={form.constructed_year}
                    onChange={(e) =>
                      updateNumber("constructed_year", e.target.value)
                    }
                    required
                  />
                </div>
                <div className="space-y-2">
                  <Label htmlFor="previous_owners">Previous Owners</Label>
                  <Input
                    id="previous_owners"
                    type="number"
                    min={0}
                    max={20}
                    value={form.previous_owners}
                    onChange={(e) =>
                      updateNumber("previous_owners", e.target.value)
                    }
                    required
                  />
                </div>
                <div className="space-y-2">
                  <Label htmlFor="rooms">Rooms</Label>
                  <Input
                    id="rooms"
                    type="number"
                    min={1}
                    max={20}
                    value={form.rooms}
                    onChange={(e) => updateNumber("rooms", e.target.value)}
                    required
                  />
                </div>
                <div className="space-y-2">
                  <Label htmlFor="bathrooms">Bathrooms</Label>
                  <Input
                    id="bathrooms"
                    type="number"
                    min={1}
                    max={20}
                    value={form.bathrooms}
                    onChange={(e) => updateNumber("bathrooms", e.target.value)}
                    required
                  />
                </div>
                <div className="space-y-2">
                  <Label htmlFor="crime_cases_reported">
                    Crime Cases Reported
                  </Label>
                  <Input
                    id="crime_cases_reported"
                    type="number"
                    min={0}
                    max={50}
                    value={form.crime_cases_reported}
                    onChange={(e) =>
                      updateNumber("crime_cases_reported", e.target.value)
                    }
                    required
                  />
                </div>
              </div>

              <Separator />

              <div className="grid gap-4 sm:grid-cols-3">
                <div className="flex items-center justify-between rounded-lg border p-3">
                  <Label htmlFor="garage" className="cursor-pointer">
                    Garage
                  </Label>
                  <Switch
                    id="garage"
                    checked={form.garage === 1}
                    onCheckedChange={(checked) =>
                      setForm((prev) => ({ ...prev, garage: checked ? 1 : 0 }))
                    }
                  />
                </div>
                <div className="flex items-center justify-between rounded-lg border p-3">
                  <Label htmlFor="garden" className="cursor-pointer">
                    Garden
                  </Label>
                  <Switch
                    id="garden"
                    checked={form.garden === 1}
                    onCheckedChange={(checked) =>
                      setForm((prev) => ({ ...prev, garden: checked ? 1 : 0 }))
                    }
                  />
                </div>
                <div className="flex items-center justify-between rounded-lg border p-3">
                  <Label
                    htmlFor="legal_cases_on_property"
                    className="cursor-pointer"
                  >
                    Legal Cases
                  </Label>
                  <Switch
                    id="legal_cases_on_property"
                    checked={form.legal_cases_on_property === 1}
                    onCheckedChange={(checked) =>
                      setForm((prev) => ({
                        ...prev,
                        legal_cases_on_property: checked ? 1 : 0,
                      }))
                    }
                  />
                </div>
              </div>
            </CardContent>
          </Card>

          {/* Financial Details */}
          <Card>
            <CardHeader>
              <CardTitle className="text-lg">Financial Profile</CardTitle>
              <CardDescription>
                Pricing, buyer income, loan terms, and affordability ratios.
              </CardDescription>
            </CardHeader>
            <CardContent className="grid gap-4 sm:grid-cols-3">
              <div className="space-y-2">
                <Label htmlFor="price">Property Price ($)</Label>
                <Input
                  id="price"
                  type="number"
                  min={1000}
                  value={form.price}
                  onChange={(e) => updateNumber("price", e.target.value)}
                  required
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="down_payment">Down Payment ($)</Label>
                <Input
                  id="down_payment"
                  type="number"
                  min={0}
                  value={form.down_payment}
                  onChange={(e) => updateNumber("down_payment", e.target.value)}
                  required
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="loan_amount">Loan Amount ($)</Label>
                <Input
                  id="loan_amount"
                  type="number"
                  min={0}
                  value={form.loan_amount}
                  onChange={(e) => updateNumber("loan_amount", e.target.value)}
                  required
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="customer_salary">Customer Salary ($)</Label>
                <Input
                  id="customer_salary"
                  type="number"
                  min={0}
                  value={form.customer_salary}
                  onChange={(e) =>
                    updateNumber("customer_salary", e.target.value)
                  }
                  required
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="monthly_expenses">Monthly Expenses ($)</Label>
                <Input
                  id="monthly_expenses"
                  type="number"
                  min={0}
                  value={form.monthly_expenses}
                  onChange={(e) =>
                    updateNumber("monthly_expenses", e.target.value)
                  }
                  required
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="loan_tenure_years">Loan Tenure (years)</Label>
                <Input
                  id="loan_tenure_years"
                  type="number"
                  min={1}
                  max={40}
                  value={form.loan_tenure_years}
                  onChange={(e) =>
                    updateNumber("loan_tenure_years", e.target.value)
                  }
                  required
                />
              </div>
              <div className="space-y-2 sm:col-span-3">
                <Label htmlFor="emi_to_income_ratio">
                  EMI-to-Income Ratio
                </Label>
                <Input
                  id="emi_to_income_ratio"
                  type="number"
                  step="0.01"
                  min={0}
                  max={5}
                  value={form.emi_to_income_ratio}
                  onChange={(e) =>
                    updateNumber("emi_to_income_ratio", e.target.value)
                  }
                  required
                />
              </div>
            </CardContent>
          </Card>

          {/* Scores & Ratings */}
          <Card>
            <CardHeader>
              <CardTitle className="text-lg">
                Buyer &amp; Neighbourhood Scores (1–10)
              </CardTitle>
              <CardDescription>
                Subjective satisfaction, neighbourhood quality, and transit
                connectivity.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <Label>Satisfaction Score</Label>
                  <Badge variant="outline">{form.satisfaction_score} / 10</Badge>
                </div>
                <Slider
                  min={1}
                  max={10}
                  step={1}
                  value={[form.satisfaction_score]}
                  onValueChange={(val) => {
                    const next = Array.isArray(val) ? val[0] : val;
                    if (typeof next === "number") {
                      setForm((prev) => ({ ...prev, satisfaction_score: next }));
                    }
                  }}
                />
              </div>

              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <Label>Neighbourhood Rating</Label>
                  <Badge variant="outline">
                    {form.neighbourhood_rating} / 10
                  </Badge>
                </div>
                <Slider
                  min={1}
                  max={10}
                  step={1}
                  value={[form.neighbourhood_rating]}
                  onValueChange={(val) => {
                    const next = Array.isArray(val) ? val[0] : val;
                    if (typeof next === "number") {
                      setForm((prev) => ({
                        ...prev,
                        neighbourhood_rating: next,
                      }));
                    }
                  }}
                />
              </div>

              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <Label>Connectivity Score</Label>
                  <Badge variant="outline">{form.connectivity_score} / 10</Badge>
                </div>
                <Slider
                  min={1}
                  max={10}
                  step={1}
                  value={[form.connectivity_score]}
                  onValueChange={(val) => {
                    const next = Array.isArray(val) ? val[0] : val;
                    if (typeof next === "number") {
                      setForm((prev) => ({ ...prev, connectivity_score: next }));
                    }
                  }}
                />
              </div>
            </CardContent>
          </Card>
        </div>

        {/* Prediction Panel */}
        <div className="lg:col-span-1">
          <div className="sticky top-6 space-y-4">
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2 text-lg">
                  <TrendingUp className="h-4 w-4 text-primary" />
                  Purchase Prediction
                </CardTitle>
                <CardDescription>
                  Submit property and buyer details to get a Buy or No Buy
                  prediction.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <Button
                  type="submit"
                  className="w-full"
                  size="lg"
                  disabled={loading}
                >
                  {loading ? (
                    <>
                      <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                      Running Prediction...
                    </>
                  ) : (
                    "Predict Buy / No Buy"
                  )}
                </Button>

                {error && (
                  <div className="rounded-lg border border-destructive/50 bg-destructive/10 p-3 text-sm text-destructive">
                    {error}
                  </div>
                )}

                {result && (
                  <div className="space-y-4 rounded-xl border bg-muted/30 p-4">
                    <div className="flex items-center justify-between">
                      <span className="text-sm font-medium text-muted-foreground">
                        Recommendation
                      </span>
                      <Badge
                        variant={isBuy ? "default" : "destructive"}
                        className={
                          isBuy
                            ? "bg-emerald-600 hover:bg-emerald-600 text-white"
                            : ""
                        }
                      >
                        {isBuy ? (
                          <CheckCircle2 className="mr-1 h-3.5 w-3.5" />
                        ) : (
                          <XCircle className="mr-1 h-3.5 w-3.5" />
                        )}
                        {result.prediction}
                      </Badge>
                    </div>

                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between text-sm">
                        <span className="text-muted-foreground">
                          Buy Probability
                        </span>
                        <span className="font-mono font-semibold">
                          {probabilityPct.toFixed(1)}%
                        </span>
                      </div>
                      <Progress value={probabilityPct} />
                    </div>

                    <Separator />

                    <div className="flex items-center justify-between text-xs text-muted-foreground">
                      <span>Decision Threshold</span>
                      <span className="font-mono">
                        {(result.threshold * 100).toFixed(1)}%
                      </span>
                    </div>
                  </div>
                )}
              </CardContent>
            </Card>
          </div>
        </div>
      </div>
    </form>
  );
}
