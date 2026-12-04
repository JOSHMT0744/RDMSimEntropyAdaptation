package remotemirroring;

import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

import rdm.network.Monitorables;
import rdm.network.NetworkProperties;

/**
 * Runtime override for the three NFR thresholds, for the threshold-tightening ablation.
 *
 * <p>The thresholds normally come from {@code config_log_files/configuration.json}
 * ({@code link_threshold}, {@code bandwidth_threshold}, {@code writing_times_threshold}), as
 * percentages of network capacity. The ablation driver runs many cells concurrently from one
 * working directory, so it cannot edit that shared file per cell - the same reason
 * {@link ScenarioOverride} exists. A cell instead passes
 * {@code -Dthresholds=L,B,W}, three percentages in the same units and order as the JSON keys,
 * and this class writes them into RDMSim's {@link Monitorables} through its public setters.
 *
 * <p>The conversion replicates {@code NetworkProperties.loadNetworkSettings()} exactly:
 * <pre>
 *   MON1 active links   = L * number_of_links      / 100   (satisfied when >=)
 *   MON2 bandwidth      = B * (number_of_links*30) / 100   (satisfied when <=)
 *   MON3 time to write  = W * (number_of_links*20) / 100   (satisfied when <=)
 * </pre>
 * and applies the same 0..100 validation the jar does. RDMSim sets the thresholds once, when
 * {@code NetworkManagment} is constructed, and never again, so a value written here holds for
 * the whole run. Every satisfaction check - {@code POMDP.getInitialStateRDM()}, the result
 * flags, the logged threshold columns - reads the same static {@code NetworkProperties.m}, so
 * one write covers all of them.
 *
 * <p>Note the directions when tightening: MON1 is a maximisation goal, so a tighter MON1
 * threshold is a <em>larger</em> L; MON2 and MON3 are minimisation goals, so tighter means a
 * <em>smaller</em> B and W. This class applies whatever it is given; the driver works out the
 * direction.
 */
public final class ThresholdOverride {
	private static final Logger log = LogManager.getLogger(ThresholdOverride.class);

	/** The JVM system property carrying "L,B,W". */
	public static final String PROPERTY = "thresholds";

	/** Per-link capacity factors, constants inside the jar's loadNetworkSettings(). */
	public static final int BANDWIDTH_PER_LINK = 30;
	public static final int WRITE_TIME_PER_LINK = 20;

	private ThresholdOverride() {
	}

	/**
	 * Apply {@code -Dthresholds} if present. Safe to call when it is not set: the values
	 * RDMSim loaded from configuration.json then stand.
	 *
	 * @param m RDMSim's monitorables, i.e. {@code NetworkProperties.m}
	 * @return the three percentages applied, or {@code null} if no override was given
	 */
	public static double[] apply(Monitorables m) {
		String spec = System.getProperty(PROPERTY);
		if (spec == null || spec.trim().isEmpty()) {
			return null;
		}
		double[] pct = parse(spec.trim());
		int links = NetworkProperties.number_of_links;
		if (links <= 0) {
			throw new RuntimeException("NetworkProperties.number_of_links is " + links
					+ "; RDMSim was not initialised before the threshold override");
		}
		// Same expression order as the jar, so the doubles are bit-identical to what a JSON
		// edit would have produced.
		m.setThresholdActiveLinks(pct[0] * (double) links / 100.0);
		m.setThresholdBandwidthConsumption(pct[1] * (double) (links * BANDWIDTH_PER_LINK) / 100.0);
		m.setThresholdTimeToWrite(pct[2] * (double) (links * WRITE_TIME_PER_LINK) / 100.0);
		log.info("NFR thresholds overridden by -D{}: links >= {}% , bandwidth <= {}%, time to write <= {}%",
				PROPERTY, pct[0], pct[1], pct[2]);
		return pct;
	}

	/** Percentage of capacity an absolute threshold corresponds to, for the run summary. */
	public static double[] percentages(double mon1, double mon2, double mon3) {
		int links = NetworkProperties.number_of_links;
		if (links <= 0) {
			return new double[] { Double.NaN, Double.NaN, Double.NaN };
		}
		return new double[] {
				100.0 * mon1 / links,
				100.0 * mon2 / (links * BANDWIDTH_PER_LINK),
				100.0 * mon3 / (links * WRITE_TIME_PER_LINK) };
	}

	/**
	 * Fail loudly if the thresholds in force differ from those the run started with.
	 *
	 * <p>RDMSim is not expected to touch them after load, but the whole threshold ablation
	 * rests on that, and a silent reset would score every tightened cell against the default
	 * thresholds while labelling it as tightened.
	 */
	public static void assertUnchanged(Monitorables m, double mon1, double mon2, double mon3, int timestep) {
		if (Math.abs(m.getThresholdActiveLinks() - mon1) > 1e-9
				|| Math.abs(m.getThresholdBandwidthConsumption() - mon2) > 1e-9
				|| Math.abs(m.getThresholdTimeToWrite() - mon3) > 1e-9) {
			throw new RuntimeException("NFR thresholds changed during the run at timestep " + timestep
					+ ": now " + m.getThresholdActiveLinks() + "/" + m.getThresholdBandwidthConsumption() + "/"
					+ m.getThresholdTimeToWrite() + ", started as " + mon1 + "/" + mon2 + "/" + mon3);
		}
	}

	private static double[] parse(String spec) {
		String[] parts = spec.split(",");
		if (parts.length != 3) {
			throw new RuntimeException("-D" + PROPERTY + " must be three comma-separated percentages "
					+ "L,B,W (links, bandwidth, time to write); got '" + spec + "'");
		}
		String[] names = { "link", "bandwidth", "writing time" };
		double[] out = new double[3];
		for (int i = 0; i < 3; i++) {
			try {
				out[i] = Double.parseDouble(parts[i].trim());
			} catch (NumberFormatException ex) {
				throw new RuntimeException("-D" + PROPERTY + ": " + names[i] + " threshold '" + parts[i].trim()
						+ "' is not a number");
			}
			// RDMSim's own validation in loadNetworkSettings().
			if (!(out[i] >= 0.0 && out[i] <= 100.0)) {
				throw new RuntimeException("-D" + PROPERTY + ": " + names[i] + " threshold must be in [0, 100]%; got "
						+ out[i]);
			}
		}
		return out;
	}
}
