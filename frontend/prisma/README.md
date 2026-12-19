# Database migrations

`schema.prisma` is the source of truth. Every change to it gets a migration in `migrations/`.
`scripts/` holds the hand-run SQL used before migrations were tracked, plus rollback scripts.

## Adding a change

1. Edit `schema.prisma`.
2. Write the SQL without touching a database:

   ```powershell
   npx prisma migrate diff --from-migrations prisma/migrations --to-schema prisma/schema.prisma --script
   ```

   This needs a shadow database; `--from-schema <copy of the old schema>` works without one.
3. Save it as `migrations/<timestamp>_<name>/migration.sql`, with a rollback script in `scripts/`.
4. Run `npx tsx __tests__/calibration-storage.test.ts`. It applies every migration to an in-memory
   PostgreSQL, never to Neon.

## Applying to Neon

1. In the Neon console, create a backup branch from `production`.
2. Once per database that existed before migrations were tracked, mark the baseline as applied. It
   describes tables that are already there, so it must not run:

   ```powershell
   npx prisma migrate resolve --applied 20261218000000_baseline
   ```
3. Apply the rest: `npx prisma migrate deploy`.
4. Confirm there is no difference left:

   ```powershell
   npx prisma migrate diff --from-config-datasource --to-schema prisma/schema.prisma
   ```
5. Deploy the application.

`20261219000000_nullable_blink_baseline` must be applied **before** the application version that
needs it: that version stores `NULL`, which the old columns reject. The previous version works with
the new columns, so there is no downtime. To undo it, deploy the previous version first, then run
`scripts/rollback_20261219_nullable_blink_baseline.sql`.
