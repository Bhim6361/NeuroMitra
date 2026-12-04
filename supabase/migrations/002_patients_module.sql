-- Safe Incremental Migration 002: Patient Management Module
-- Does NOT drop or recreate any existing tables or delete existing data.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Create patients table
CREATE TABLE IF NOT EXISTS public.patients (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_user_id text,
    patient_code text NOT NULL UNIQUE,
    full_name text NOT NULL,
    age integer CHECK (age IS NULL OR (age >= 0 AND age <= 130)),
    gender text,
    contact_number text,
    medical_history text,
    seizure_history text,
    caregiver_name text,
    caregiver_contact text,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_patients_owner_user_id ON public.patients(owner_user_id);
CREATE INDEX IF NOT EXISTS idx_patients_patient_code ON public.patients(patient_code);

-- 2. Add patient_id foreign keys safely to existing clinical tables
ALTER TABLE public.eeg_sessions
    ADD COLUMN IF NOT EXISTS patient_id uuid REFERENCES public.patients(id) ON DELETE SET NULL;
CREATE INDEX IF NOT EXISTS idx_eeg_sessions_patient_id ON public.eeg_sessions(patient_id);

ALTER TABLE public.prediction_history
    ADD COLUMN IF NOT EXISTS patient_id uuid REFERENCES public.patients(id) ON DELETE SET NULL;
CREATE INDEX IF NOT EXISTS idx_prediction_history_patient_id ON public.prediction_history(patient_id);

ALTER TABLE public.caregiver_alerts
    ADD COLUMN IF NOT EXISTS patient_id uuid REFERENCES public.patients(id) ON DELETE SET NULL;
CREATE INDEX IF NOT EXISTS idx_caregiver_alerts_patient_id ON public.caregiver_alerts(patient_id);

-- Convert seizure_forecasts.patient_id to uuid FK if it was created as text without FK
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = 'seizure_forecasts'
          AND column_name = 'patient_id' AND data_type = 'text'
    ) THEN
        ALTER TABLE public.seizure_forecasts
            ALTER COLUMN patient_id TYPE uuid
            USING (CASE WHEN patient_id ~* '^[0-9a-f-]{36}$' THEN patient_id::uuid ELSE NULL END);
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM information_schema.table_constraints
        WHERE table_schema = 'public' AND table_name = 'seizure_forecasts'
          AND constraint_name = 'fk_seizure_forecasts_patient_id'
    ) THEN
        ALTER TABLE public.seizure_forecasts
            ADD CONSTRAINT fk_seizure_forecasts_patient_id
            FOREIGN KEY (patient_id) REFERENCES public.patients(id) ON DELETE SET NULL;
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_seizure_forecasts_patient_id ON public.seizure_forecasts(patient_id);

-- 3. Enable Row Level Security on patients and enforce owner-scoped access policies
ALTER TABLE public.patients ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'patients' AND policyname = 'Owner access to patients'
    ) THEN
        CREATE POLICY "Owner access to patients"
            ON public.patients FOR ALL TO authenticated
            USING (owner_user_id = auth.uid()::text)
            WITH CHECK (owner_user_id = auth.uid()::text);
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'eeg_sessions' AND policyname = 'Patient-scoped access to eeg_sessions'
    ) THEN
        CREATE POLICY "Patient-scoped access to eeg_sessions"
            ON public.eeg_sessions FOR ALL TO authenticated
            USING (
                patient_id IS NULL OR EXISTS (
                    SELECT 1 FROM public.patients p
                    WHERE p.id = eeg_sessions.patient_id AND p.owner_user_id = auth.uid()::text
                )
            )
            WITH CHECK (
                patient_id IS NULL OR EXISTS (
                    SELECT 1 FROM public.patients p
                    WHERE p.id = eeg_sessions.patient_id AND p.owner_user_id = auth.uid()::text
                )
            );
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'prediction_history' AND policyname = 'Patient-scoped access to prediction_history'
    ) THEN
        CREATE POLICY "Patient-scoped access to prediction_history"
            ON public.prediction_history FOR ALL TO authenticated
            USING (
                patient_id IS NULL OR EXISTS (
                    SELECT 1 FROM public.patients p
                    WHERE p.id = prediction_history.patient_id AND p.owner_user_id = auth.uid()::text
                )
            )
            WITH CHECK (
                patient_id IS NULL OR EXISTS (
                    SELECT 1 FROM public.patients p
                    WHERE p.id = prediction_history.patient_id AND p.owner_user_id = auth.uid()::text
                )
            );
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'caregiver_alerts' AND policyname = 'Patient-scoped access to caregiver_alerts'
    ) THEN
        CREATE POLICY "Patient-scoped access to caregiver_alerts"
            ON public.caregiver_alerts FOR ALL TO authenticated
            USING (
                patient_id IS NULL OR EXISTS (
                    SELECT 1 FROM public.patients p
                    WHERE p.id = caregiver_alerts.patient_id AND p.owner_user_id = auth.uid()::text
                )
            )
            WITH CHECK (
                patient_id IS NULL OR EXISTS (
                    SELECT 1 FROM public.patients p
                    WHERE p.id = caregiver_alerts.patient_id AND p.owner_user_id = auth.uid()::text
                )
            );
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'seizure_forecasts' AND policyname = 'Patient-scoped access to seizure_forecasts'
    ) THEN
        CREATE POLICY "Patient-scoped access to seizure_forecasts"
            ON public.seizure_forecasts FOR ALL TO authenticated
            USING (
                patient_id IS NULL OR EXISTS (
                    SELECT 1 FROM public.patients p
                    WHERE p.id = seizure_forecasts.patient_id AND p.owner_user_id = auth.uid()::text
                )
            )
            WITH CHECK (
                patient_id IS NULL OR EXISTS (
                    SELECT 1 FROM public.patients p
                    WHERE p.id = seizure_forecasts.patient_id AND p.owner_user_id = auth.uid()::text
                )
            );
    END IF;
END $$;
