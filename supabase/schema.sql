-- NeuroMitra Supabase PostgreSQL & Storage Schema (Idempotent - Safe to run repeatedly)
-- Does NOT drop existing tables or delete existing data.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Uploaded EEG Sessions
CREATE TABLE IF NOT EXISTS public.eeg_sessions (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    file_name text NOT NULL,
    storage_bucket text NOT NULL DEFAULT 'eeg-uploads',
    storage_path text NOT NULL,
    file_size_bytes bigint NOT NULL DEFAULT 0 CHECK (file_size_bytes >= 0),
    sample_count integer NOT NULL CHECK (sample_count >= 0),
    channel_count integer NOT NULL CHECK (channel_count >= 1),
    channel_names jsonb NOT NULL DEFAULT '[]'::jsonb,
    sampling_frequency double precision CHECK (sampling_frequency IS NULL OR sampling_frequency > 0),
    duration_seconds double precision CHECK (duration_seconds IS NULL OR duration_seconds >= 0),
    signal_quality text NOT NULL DEFAULT 'UNCERTAIN',
    signal_quality_details jsonb NOT NULL DEFAULT '{}'::jsonb,
    upload_status text NOT NULL DEFAULT 'uploaded',
    created_at timestamptz NOT NULL DEFAULT now()
);

-- 2. Prediction History
CREATE TABLE IF NOT EXISTS public.prediction_history (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id uuid REFERENCES public.eeg_sessions(id) ON DELETE SET NULL,
    prediction_label text NOT NULL CHECK (prediction_label IN ('NORMAL', 'SEIZURE ALERT', 'UNCERTAIN')),
    confidence double precision CHECK (confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)),
    seizure_probability double precision CHECK (seizure_probability IS NULL OR (seizure_probability >= 0.0 AND seizure_probability <= 1.0)),
    signal_quality text NOT NULL DEFAULT 'UNCERTAIN',
    signal_quality_ok boolean NOT NULL DEFAULT false,
    window_count integer NOT NULL DEFAULT 0 CHECK (window_count >= 0),
    model_version text,
    model_status text NOT NULL DEFAULT 'completed',
    details jsonb NOT NULL DEFAULT '{}'::jsonb,
    prediction_timestamp timestamptz NOT NULL DEFAULT now(),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_prediction_history_session_id
    ON public.prediction_history(session_id);
CREATE INDEX IF NOT EXISTS idx_prediction_history_created_at
    ON public.prediction_history(created_at DESC);

-- 3. Caregiver Alerts (Strictly linked to actual SEIZURE ALERT predictions; UNIQUE prediction_id prevents duplicates)
CREATE TABLE IF NOT EXISTS public.caregiver_alerts (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    prediction_id uuid NOT NULL UNIQUE REFERENCES public.prediction_history(id) ON DELETE CASCADE,
    session_id uuid REFERENCES public.eeg_sessions(id) ON DELETE SET NULL,
    prediction_label text NOT NULL CHECK (prediction_label = 'SEIZURE ALERT'),
    alert_status text NOT NULL DEFAULT 'Active' CHECK (alert_status IN ('Active', 'Acknowledged', 'Resolved')),
    severity text NOT NULL DEFAULT 'High' CHECK (severity IN ('High', 'Moderate', 'Low')),
    is_demo boolean NOT NULL DEFAULT false,
    message text NOT NULL,
    alert_date date NOT NULL DEFAULT (now() AT TIME ZONE 'UTC')::date,
    alert_time time NOT NULL DEFAULT (now() AT TIME ZONE 'UTC')::time,
    alert_timestamp timestamptz NOT NULL DEFAULT now(),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_caregiver_alerts_timestamp
    ON public.caregiver_alerts(alert_timestamp DESC);

-- 4. Model Performance Metrics (Patient-wise holdout evaluation records)
CREATE TABLE IF NOT EXISTS public.model_performance_metrics (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    model_name text NOT NULL,
    model_version text,
    evaluation_protocol text NOT NULL DEFAULT 'patient_wise_holdout',
    accuracy double precision CHECK (accuracy IS NULL OR (accuracy >= 0.0 AND accuracy <= 100.0)),
    precision double precision CHECK (precision IS NULL OR (precision >= 0.0 AND precision <= 100.0)),
    recall double precision CHECK (recall IS NULL OR (recall >= 0.0 AND recall <= 100.0)),
    f1_score double precision CHECK (f1_score IS NULL OR (f1_score >= 0.0 AND f1_score <= 100.0)),
    seizure_sensitivity double precision CHECK (seizure_sensitivity IS NULL OR (seizure_sensitivity >= 0.0 AND seizure_sensitivity <= 100.0)),
    false_alarms_per_hour double precision CHECK (false_alarms_per_hour IS NULL OR false_alarms_per_hour >= 0.0),
    detection_delay_seconds double precision CHECK (detection_delay_seconds IS NULL OR detection_delay_seconds >= 0.0),
    records jsonb,
    evaluated_at timestamptz NOT NULL DEFAULT now(),
    created_at timestamptz NOT NULL DEFAULT now()
);

-- Enable Row Level Security (RLS) on all tables
ALTER TABLE public.eeg_sessions ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.prediction_history ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.caregiver_alerts ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.model_performance_metrics ENABLE ROW LEVEL SECURITY;

-- Safe policies for authenticated callers (no unrestricted public/anon access)
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'eeg_sessions' AND policyname = 'Authenticated access to eeg_sessions'
    ) THEN
        CREATE POLICY "Authenticated access to eeg_sessions"
            ON public.eeg_sessions FOR ALL TO authenticated
            USING (true) WITH CHECK (true);
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'prediction_history' AND policyname = 'Authenticated access to prediction_history'
    ) THEN
        CREATE POLICY "Authenticated access to prediction_history"
            ON public.prediction_history FOR ALL TO authenticated
            USING (true) WITH CHECK (true);
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'caregiver_alerts' AND policyname = 'Authenticated access to caregiver_alerts'
    ) THEN
        CREATE POLICY "Authenticated access to caregiver_alerts"
            ON public.caregiver_alerts FOR ALL TO authenticated
            USING (true) WITH CHECK (true);
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'model_performance_metrics' AND policyname = 'Authenticated read of model_performance_metrics'
    ) THEN
        CREATE POLICY "Authenticated read of model_performance_metrics"
            ON public.model_performance_metrics FOR SELECT TO authenticated
            USING (true);
    END IF;
END $$;

-- 5. 2-Hour Seizure Forecasts (Research Prototype)
CREATE TABLE IF NOT EXISTS public.seizure_forecasts (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id uuid REFERENCES public.eeg_sessions(id) ON DELETE SET NULL,
    patient_id text,
    forecast_status text NOT NULL CHECK (
        forecast_status IN ('ELEVATED_RISK', 'LOWER_RISK', 'UNCERTAIN', 'MODEL_UNAVAILABLE')
    ),
    risk_score numeric CHECK (risk_score IS NULL OR (risk_score >= 0.0 AND risk_score <= 1.0)),
    forecast_horizon_minutes integer NOT NULL DEFAULT 120 CHECK (forecast_horizon_minutes > 0),
    model_version text,
    signal_quality text NOT NULL DEFAULT 'UNCERTAIN',
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_seizure_forecasts_created_at
    ON public.seizure_forecasts(created_at DESC);

ALTER TABLE public.seizure_forecasts ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'seizure_forecasts' AND policyname = 'Authenticated access to seizure_forecasts'
    ) THEN
        CREATE POLICY "Authenticated access to seizure_forecasts"
            ON public.seizure_forecasts FOR ALL TO authenticated
            USING (true) WITH CHECK (true);
    END IF;
END $$;

-- Allow caregiver_alerts to link to either a detection prediction_id or a forecast_id
ALTER TABLE public.caregiver_alerts
    ALTER COLUMN prediction_id DROP NOT NULL;
ALTER TABLE public.caregiver_alerts
    ADD COLUMN IF NOT EXISTS forecast_id uuid UNIQUE REFERENCES public.seizure_forecasts(id) ON DELETE CASCADE;
ALTER TABLE public.caregiver_alerts
    ADD COLUMN IF NOT EXISTS notification_type text NOT NULL DEFAULT 'database_record';

-- Private Storage bucket for raw EEG CSV files
INSERT INTO storage.buckets (id, name, public)
VALUES ('eeg-uploads', 'eeg-uploads', false)
ON CONFLICT (id) DO NOTHING;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_policies WHERE schemaname = 'storage' AND tablename = 'objects' AND policyname = 'Authenticated eeg-uploads access'
    ) THEN
        CREATE POLICY "Authenticated eeg-uploads access"
            ON storage.objects FOR ALL TO authenticated
            USING (bucket_id = 'eeg-uploads')
            WITH CHECK (bucket_id = 'eeg-uploads');
    END IF;
END $$;
