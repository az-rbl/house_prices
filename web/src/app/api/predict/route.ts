import { NextResponse } from "next/server";
import type { PredictionInput, PredictionResult } from "@/lib/house-schema";

const NUMERIC_FIELDS: (keyof PredictionInput)[] = [
  "property_size_sqft",
  "price",
  "constructed_year",
  "previous_owners",
  "rooms",
  "bathrooms",
  "garage",
  "garden",
  "crime_cases_reported",
  "legal_cases_on_property",
  "customer_salary",
  "loan_amount",
  "loan_tenure_years",
  "monthly_expenses",
  "down_payment",
  "emi_to_income_ratio",
  "satisfaction_score",
  "neighbourhood_rating",
  "connectivity_score",
];

const STRING_FIELDS: (keyof PredictionInput)[] = [
  "country",
  "city",
  "property_type",
  "furnishing_status",
];

export async function POST(request: Request) {
  try {
    const body = (await request.json()) as Record<string, unknown>;

    for (const field of STRING_FIELDS) {
      if (typeof body[field] !== "string" || body[field].trim() === "") {
        return NextResponse.json(
          { error: `Missing or invalid field: ${field}` },
          { status: 400 }
        );
      }
    }

    const sanitized: Record<string, string | number> = {
      country: String(body.country),
      city: String(body.city),
      property_type: String(body.property_type),
      furnishing_status: String(body.furnishing_status),
    };

    for (const field of NUMERIC_FIELDS) {
      const val = Number(body[field]);
      if (!Number.isFinite(val)) {
        return NextResponse.json(
          { error: `Invalid numeric value for ${field}` },
          { status: 400 }
        );
      }
      sanitized[field] = val;
    }

    const baseUrl = (
      process.env.INFERENCE_SERVICE_URL || "http://127.0.0.1:8000"
    ).replace(/\/+$/, "");

    const headers: Record<string, string> = {
      "Content-Type": "application/json",
    };
    if (process.env.INFERENCE_API_KEY) {
      headers["X-API-Key"] = process.env.INFERENCE_API_KEY;
    }

    const upstream = await fetch(`${baseUrl}/predict`, {
      method: "POST",
      headers,
      body: JSON.stringify(sanitized),
      cache: "no-store",
      signal: AbortSignal.timeout(15000),
    });

    const data = await upstream.json().catch(() => null);

    if (!upstream.ok) {
      const detail =
        (data && (data.detail || data.error)) ||
        `Inference service returned HTTP ${upstream.status}`;
      return NextResponse.json({ error: detail }, { status: 502 });
    }

    return NextResponse.json(data as PredictionResult);
  } catch (err) {
    const isTimeout = err instanceof Error && err.name === "TimeoutError";
    const message =
      err instanceof Error ? err.message : "Failed to reach inference service";
    return NextResponse.json(
      { error: isTimeout ? "Inference service timed out" : message },
      { status: isTimeout ? 504 : 502 }
    );
  }
}
