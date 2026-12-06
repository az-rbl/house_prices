import { PredictionForm } from "@/components/prediction-form";

export default function HomePage() {
  return (
    <main className="min-h-screen bg-background">
      <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6 lg:px-8">
        <div className="mb-8 space-y-2">
          <h1 className="text-3xl font-bold tracking-tight">
            House Purchase Predictor
          </h1>
          <p className="text-muted-foreground">
            Enter property specifications, location, and buyer financials to
            predict whether a purchase is a <strong>Buy</strong> or{" "}
            <strong>No Buy</strong>.
          </p>
        </div>

        <PredictionForm />
      </div>
    </main>
  );
}
