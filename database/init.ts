import { pool } from './client';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

async function initializeDatabase() {
  console.log('Connecting to database...');
  let client;
  try {
    client = await pool.connect();
    console.log('Enabling extensions...');
    try {
      await client.query('CREATE EXTENSION IF NOT EXISTS timescaledb;');
      console.log('✅ TimescaleDB extension enabled.');
    } catch (e) {
      console.warn('⚠️ TimescaleDB extension not available, skipping...');
    }
    await client.query('CREATE EXTENSION IF NOT EXISTS postgis;');
    console.log('✅ PostGIS extension enabled.');

    const schemaPath = path.join(__dirname, 'schema.sql');
    const schemaSql = fs.readFileSync(schemaPath, 'utf8');
    
    console.log('Executing schema.sql...');
    await client.query(schemaSql);
    console.log('✅ Database initialized successfully with PostGIS and TimescaleDB tables!');
  } catch (error) {
    console.error('❌ Error initializing database:', error);
  } finally {
    if (client) client.release();
    await pool.end();
  }
}

initializeDatabase();
